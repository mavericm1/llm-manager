package router

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// newExternalAdapter builds a validated external adapter for router tests.
func newExternalAdapter(t *testing.T, name string, cfg config.ExternalEngineConfig) *external.Adapter {
	t.Helper()
	if cfg.Executable == "" {
		cfg.Executable = "/usr/local/bin/custom-server"
	}
	if len(cfg.Formats) == 0 {
		cfg.Formats = []string{"gguf"}
	}
	if cfg.Backend == "" {
		cfg.Backend = "cpu"
	}
	if len(cfg.Args) == 0 {
		if slices.Contains(cfg.Formats, "safetensors") && !slices.Contains(cfg.Formats, "gguf") {
			cfg.Args = []string{"--host", "${HOST}", "--port", "${PORT}", "--model-dir", "${MODEL_DIR}"}
		} else {
			cfg.Args = []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"}
		}
	}
	a, err := external.NewAdapter(name, cfg, nil)
	if err != nil {
		t.Fatalf("external.NewAdapter(%q): %v", name, err)
	}
	return a
}

// newExternalEntry constructs a provisioned CatalogEntry backed by an external
// engine adapter, using the adapter's ConfigDigest as Engine.Digest so distinct
// configs produce distinct ResidencyKeys even when sharing the same executable.
func newExternalEntry(t *testing.T, publicID string, a *external.Adapter, weightsBytes uint64) CatalogEntry {
	t.Helper()
	cfg := a.ExternalConfig()
	format := cfg.Formats[0]
	sum := sha256.Sum256([]byte("ext-model:" + publicID))
	var members []adapters.ResolvedMember
	if format == "safetensors" {
		members = []adapters.ResolvedMember{
			{
				Role:         adapters.RoleConfig,
				RelativePath: "config.json",
				AbsPath:      "/models/" + publicID + "/config.json",
				Size:         1024,
				SHA256:       strings.Repeat("c", 64),
			},
			{
				Role:         adapters.RoleWeights,
				RelativePath: "model.safetensors",
				AbsPath:      "/models/" + publicID + "/model.safetensors",
				Size:         int64(weightsBytes),
				SHA256:       strings.Repeat("a", 64),
			},
		}
	} else {
		members = []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: publicID + ".gguf",
			AbsPath:      "/models/" + publicID + "/" + publicID + ".gguf",
			Size:         int64(weightsBytes),
			SHA256:       strings.Repeat("a", 64),
		}}
	}
	w := adapters.Workload{
		ID: publicID,
		ModelSet: store.ModelSet{
			SetDigest: hex.EncodeToString(sum[:]),
			Format:    format,
			Origin:    store.OriginHub,
			BaseDir:   "/models/" + publicID,
		},
		Members: members,
		Engine: adapters.EngineRef{
			Digest:         a.ConfigDigest(),
			ExecutablePath: cfg.Executable,
			Name:           a.Name(),
			Variant:        "external",
			Version:        "external",
			Adapter:        a.Name(),
			AdapterVersion: a.Version(),
			Backend:        cfg.Backend,
			Linkage:        adapters.LinkageExternal,
			Origin:         adapters.OriginExternal,
		},
		PublicModelID: publicID,
	}
	var nativeAPIs NativeAPIs
	resp, msg, count := a.DeclaredNativeAPIs()
	if resp {
		nativeAPIs |= Responses
	}
	if msg {
		nativeAPIs |= Messages
	}
	if count {
		nativeAPIs |= CountTokens
	}
	return CatalogEntry{
		PublicID:      publicID,
		Workload:      w,
		Capabilities:  a.Capabilities(w.Engine),
		NativeAPIs:    nativeAPIs,
		EmbeddingMode: a.EmbeddingsOnly(),
		Provisioned:   true,
		Adapter:       a,
	}
}

// workloadCapturingLoader wraps a fake.Loader and records every started
// workload (including post-placement RuntimeOptions) while optionally routing
// traffic to a custom upstream URL per residency key.
type workloadCapturingLoader struct {
	inner *fake.Loader

	mu        sync.Mutex
	workloads []adapters.Workload
	endpoints map[string]string // optional ResidencyKey -> upstream URL
	defaultEP string
}

func newWorkloadCapturingLoader(t *testing.T, cfg fake.LoaderConfig, defaultEP string) *workloadCapturingLoader {
	t.Helper()
	inner, err := fake.NewLoader(cfg)
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })
	return &workloadCapturingLoader{
		inner:     inner,
		endpoints: map[string]string{},
		defaultEP: defaultEP,
	}
}

func (l *workloadCapturingLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	h, err := l.inner.Start(ctx, w)
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	l.workloads = append(l.workloads, w)
	ep := l.endpoints[w.ResidencyKey()]
	if ep == "" {
		ep = l.defaultEP
	}
	l.mu.Unlock()
	if ep != "" {
		return nativeHandle{ProcessHandle: h, endpoint: ep}, nil
	}
	return h, nil
}

func (l *workloadCapturingLoader) startCount() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.workloads)
}

func (l *workloadCapturingLoader) startedWorkloads() []adapters.Workload {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]adapters.Workload(nil), l.workloads...)
}

// TestExternalNativeForwardingAndModelTranslation verifies explicit external
// catalog selection, native forwarding across all supported routes
// (/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages,
// /v1/messages/count_tokens, /v1/embeddings), public->upstream_model_id
// translation, and unsupported endpoint rejection (HTTP 400).
func TestExternalNativeForwardingAndModelTranslation(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var gotPaths []string
	var gotModels []string

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read error", http.StatusInternalServerError)
			return
		}
		var payload map[string]any
		_ = json.Unmarshal(body, &payload)
		modelStr, _ := payload["model"].(string)

		mu.Lock()
		gotPaths = append(gotPaths, r.URL.Path)
		gotModels = append(gotModels, modelStr)
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, `{"ok":true,"path":%q,"upstream_model":%q}`, r.URL.Path, modelStr)
	}))
	t.Cleanup(upstream.Close)

	genAdapter := newExternalAdapter(t, "custom-gen", config.ExternalEngineConfig{
		UpstreamModelID: "internal-gen-v2",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions:      true,
			Completions:          true,
			Responses:            true,
			AnthropicMessages:    true,
			AnthropicCountTokens: true,
		},
	})
	embAdapter := newExternalAdapter(t, "custom-emb", config.ExternalEngineConfig{
		UpstreamModelID: "internal-emb-v1",
		Capabilities: config.ExternalCapabilitiesConfig{
			Embeddings: true,
		},
	})

	genEntry := newExternalEntry(t, "pub/gen", genAdapter, 4096)
	embEntry := newExternalEntry(t, "pub/emb", embAdapter, 4096)

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, upstream.URL)
	_, srv := testRouter(t, Config{MaxLoaded: 2, MinResidency: 10 * time.Millisecond}, loader, genEntry, embEntry)

	cases := []struct {
		path      string
		body      string
		wantModel string
	}{
		{"/v1/chat/completions", `{"model":"pub/gen","messages":[{"role":"user","content":"hi"}]}`, "internal-gen-v2"},
		{"/v1/completions", `{"model":"pub/gen","prompt":"hi"}`, "internal-gen-v2"},
		{"/v1/responses", `{"model":"pub/gen","input":"hi"}`, "internal-gen-v2"},
		{"/v1/messages", `{"model":"pub/gen","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "internal-gen-v2"},
		{"/v1/messages/count_tokens", `{"model":"pub/gen","messages":[{"role":"user","content":"hi"}]}`, "internal-gen-v2"},
		{"/v1/embeddings", `{"model":"pub/emb","input":"hello"}`, "internal-emb-v1"},
	}

	for _, tc := range cases {
		status, body := nativePost(t, srv, tc.path, tc.body, nil)
		if status != http.StatusOK {
			t.Fatalf("POST %s status = %d, want 200; body=%s", tc.path, status, body)
		}
		if !strings.Contains(body, fmt.Sprintf(`"upstream_model":%q`, tc.wantModel)) {
			t.Errorf("POST %s body = %s, want translated upstream_model %q", tc.path, body, tc.wantModel)
		}
	}

	// Unsupported endpoint rejection: genEntry does NOT support /v1/embeddings;
	// embEntry does NOT support /v1/chat/completions or /v1/responses.
	unsupported := []struct {
		path string
		body string
	}{
		{"/v1/embeddings", `{"model":"pub/gen","input":"nope"}`},
		{"/v1/chat/completions", `{"model":"pub/emb","messages":[{"role":"user","content":"nope"}]}`},
		{"/v1/responses", `{"model":"pub/emb","input":"nope"}`},
		{"/v1/messages", `{"model":"pub/emb","max_tokens":8,"messages":[{"role":"user","content":"nope"}]}`},
	}
	for _, tc := range unsupported {
		status, body := nativePost(t, srv, tc.path, tc.body, nil)
		if status != http.StatusBadRequest {
			t.Errorf("unsupported POST %s status = %d, want 400; body=%s", tc.path, status, body)
		}
	}

	// Unknown public model returns 404 without starting anything.
	startsBefore := loader.startCount()
	status, _ := nativePost(t, srv, "/v1/chat/completions", `{"model":"unknown/model","messages":[]}`, nil)
	if status != http.StatusNotFound {
		t.Errorf("unknown model status = %d, want 404", status)
	}
	if loader.startCount() != startsBefore {
		t.Errorf("unknown model triggered loader start: %d -> %d", startsBefore, loader.startCount())
	}

	mu.Lock()
	defer mu.Unlock()
	if len(gotPaths) != len(cases) {
		t.Fatalf("upstream received %d requests, want %d: %v", len(gotPaths), len(cases), gotPaths)
	}
	for i, tc := range cases {
		if gotPaths[i] != tc.path || gotModels[i] != tc.wantModel {
			t.Errorf("request %d = (%s, %s), want (%s, %s)", i, gotPaths[i], gotModels[i], tc.path, tc.wantModel)
		}
	}
}

// TestExternalStreamingSSEPassthrough verifies unbuffered SSE passthrough for
// an external engine without buffering until EOF.
func TestExternalStreamingSSEPassthrough(t *testing.T) {
	t.Parallel()

	chunk2Gate := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "no flusher", http.StatusInternalServerError)
			return
		}
		_, _ = io.WriteString(w, "data: {\"delta\":\"first\"}\n\n")
		flusher.Flush()
		<-chunk2Gate
		_, _ = io.WriteString(w, "data: {\"delta\":\"second\"}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	t.Cleanup(upstream.Close)

	a := newExternalAdapter(t, "stream-ext", config.ExternalEngineConfig{
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	})
	entry := newExternalEntry(t, "ext-stream", a, 4096)
	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, upstream.URL)
	_, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("ext-stream", true))
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("SSE status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("SSE Content-Type = %q, want text/event-stream", ct)
	}

	// Read first chunk BEFORE opening chunk2Gate to prove unbuffered streaming.
	scanner := bufio.NewScanner(resp.Body)
	gotFirst := make(chan string, 1)
	go func() {
		for scanner.Scan() {
			line := scanner.Text()
			if strings.HasPrefix(line, "data:") {
				gotFirst <- line
				return
			}
		}
	}()
	select {
	case line := <-gotFirst:
		if !strings.Contains(line, "first") {
			t.Fatalf("first SSE line = %q, want first chunk", line)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for first SSE chunk (proxy appears buffered)")
	}

	close(chunk2Gate)
	var rest []string
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data:") {
			rest = append(rest, line)
		}
	}
	if len(rest) != 2 || !strings.Contains(rest[0], "second") || !strings.Contains(rest[1], "[DONE]") {
		t.Errorf("remaining SSE lines = %v, want second + [DONE]", rest)
	}
}

// TestExternalAuthBearerAndAnthropicKey verifies Bearer auth on OpenAI routes
// and both Bearer and x-api-key auth on Anthropic routes for external entries,
// while verifying router credentials are never leaked upstream.
func TestExternalAuthBearerAndAnthropicKey(t *testing.T) {
	t.Parallel()

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("X-Api-Key") != "" {
			t.Errorf("router credential leaked upstream: auth=%q x-api-key=%q",
				r.Header.Get("Authorization"), r.Header.Get("X-Api-Key"))
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	t.Cleanup(upstream.Close)

	a := newExternalAdapter(t, "auth-ext", config.ExternalEngineConfig{
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions:      true,
			AnthropicMessages:    true,
			AnthropicCountTokens: true,
		},
	})
	entry := newExternalEntry(t, "ext-auth", a, 4096)
	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, upstream.URL)
	_, srv := testRouter(t, Config{Host: "0.0.0.0", APIKey: "secret-ext-key"}, loader, entry)

	// Missing credentials -> 401.
	if st, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("ext-auth", false), nil); st != http.StatusUnauthorized {
		t.Errorf("unauthenticated chat status = %d, want 401", st)
	}
	if st, _ := nativePost(t, srv, "/v1/messages", `{"model":"ext-auth","max_tokens":8,"messages":[]}`, nil); st != http.StatusUnauthorized {
		t.Errorf("unauthenticated messages status = %d, want 401", st)
	}

	// Wrong credentials -> 401.
	if st, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("ext-auth", false), http.Header{"Authorization": {"Bearer wrong"}}); st != http.StatusUnauthorized {
		t.Errorf("wrong bearer status = %d, want 401", st)
	}
	if st, _ := nativePost(t, srv, "/v1/messages", `{"model":"ext-auth","max_tokens":8,"messages":[]}`, http.Header{"X-Api-Key": {"wrong"}}); st != http.StatusUnauthorized {
		t.Errorf("wrong x-api-key status = %d, want 401", st)
	}

	// x-api-key is NOT accepted on OpenAI routes -> 401.
	if st, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("ext-auth", false), http.Header{"X-Api-Key": {"secret-ext-key"}}); st != http.StatusUnauthorized {
		t.Errorf("x-api-key on OpenAI route status = %d, want 401", st)
	}

	// Valid Bearer on OpenAI and Anthropic routes -> 200.
	if st, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("ext-auth", false), http.Header{"Authorization": {"Bearer secret-ext-key"}}); st != http.StatusOK {
		t.Errorf("valid bearer on chat status = %d, want 200", st)
	}
	if st, _ := nativePost(t, srv, "/v1/messages", `{"model":"ext-auth","max_tokens":8,"messages":[]}`, http.Header{"Authorization": {"Bearer secret-ext-key"}}); st != http.StatusOK {
		t.Errorf("valid bearer on messages status = %d, want 200", st)
	}

	// Valid x-api-key on Anthropic routes -> 200.
	if st, _ := nativePost(t, srv, "/v1/messages", `{"model":"ext-auth","max_tokens":8,"messages":[]}`, http.Header{"X-Api-Key": {"secret-ext-key"}}); st != http.StatusOK {
		t.Errorf("valid x-api-key on messages status = %d, want 200", st)
	}
	if st, _ := nativePost(t, srv, "/v1/messages/count_tokens", `{"model":"ext-auth","messages":[]}`, http.Header{"X-Api-Key": {"secret-ext-key"}}); st != http.StatusOK {
		t.Errorf("valid x-api-key on count_tokens status = %d, want 200", st)
	}
}

// TestExternalColdLoadCoalescing verifies that N concurrent requests for the
// same cold external catalog entry coalesce into exactly ONE loader.Start.
func TestExternalColdLoadCoalescing(t *testing.T) {
	t.Parallel()

	a := newExternalAdapter(t, "coalesce-ext", config.ExternalEngineConfig{
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	})
	entry := newExternalEntry(t, "ext-cold", a, 4096)
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 120 * time.Millisecond})
	rt, srv := testRouter(t, Config{MaxLoaded: 1, LoadTimeout: 10 * time.Second}, loader, entry)

	const n = 6
	var wg sync.WaitGroup
	errs := make(chan error, n)
	for range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp := postJSON(t, srv, "/v1/chat/completions", chatBody("ext-cold", false))
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != http.StatusOK {
				b, _ := io.ReadAll(resp.Body)
				errs <- fmt.Errorf("status=%d body=%s", resp.StatusCode, string(b))
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent request failed: %v", err)
	}
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1 (single-flight coalescing)", got)
	}
	snap := rt.MetricsSnapshot()
	ep := endpointTiming(t, snap, "/v1/chat/completions")
	if snap.ColdLoad == nil || snap.ColdLoad.Count != 1 || snap.ColdLoad.SumSeconds < .1 || ep.Admission == nil || ep.Admission.Count != n {
		t.Fatalf("expected one startup and %d admissions, got load %+v, admission %+v", n, snap.ColdLoad, ep.Admission)
	}
}

// TestExternalResidencyIsolationSameExecutable verifies that two external
// engine configs pointing at the exact same executable binary but with
// different args/config produce distinct Engine.Digest values, distinct
// ResidencyKeys, and distinct resident processes.
func TestExternalResidencyIsolationSameExecutable(t *testing.T) {
	t.Parallel()

	const sharedExec = "/usr/local/bin/shared-external-server"
	a1 := newExternalAdapter(t, "ext-a", config.ExternalEngineConfig{
		Executable: sharedExec,
		Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--profile", "fast"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	a2 := newExternalAdapter(t, "ext-b", config.ExternalEngineConfig{
		Executable: sharedExec,
		Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--profile", "accurate"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	if a1.ConfigDigest() == a2.ConfigDigest() {
		t.Fatalf("distinct configs produced identical digest %q", a1.ConfigDigest())
	}

	// Same model weights, same executable, different external engine configs.
	entry1 := newExternalEntry(t, "shared-model-fast", a1, 4096)
	entry2 := newExternalEntry(t, "shared-model-accurate", a2, 4096)
	entry2.Workload.ModelSet = entry1.Workload.ModelSet
	entry2.Workload.Members = entry1.Workload.Members

	if entry1.Workload.ResidencyKey() == entry2.Workload.ResidencyKey() {
		t.Fatalf("same residency key %q for distinct external configs sharing executable", entry1.Workload.ResidencyKey())
	}

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{MaxLoaded: 2, MinResidency: 10 * time.Millisecond}, loader, entry1, entry2)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	l1, err := rt.sched.Acquire(ctx, entry1)
	if err != nil {
		t.Fatalf("Acquire entry1: %v", err)
	}
	defer l1.Release()

	l2, err := rt.sched.Acquire(ctx, entry2)
	if err != nil {
		t.Fatalf("Acquire entry2: %v", err)
	}
	defer l2.Release()

	if l1.Endpoint() == l2.Endpoint() {
		t.Errorf("both external entries resolved to identical endpoint %q, want distinct resident processes", l1.Endpoint())
	}
	if loader.startCount() != 2 {
		t.Errorf("loader starts = %d, want 2 distinct resident processes", loader.startCount())
	}
}

// TestExternalQueueFullRejection verifies that exceeding MaxQueueDepth while
// an external engine cold load is blocked returns HTTP 429 (queue_full).
func TestExternalQueueFullRejection(t *testing.T) {
	t.Parallel()

	a := newExternalAdapter(t, "queue-ext", config.ExternalEngineConfig{
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	})
	entry := newExternalEntry(t, "ext-queue", a, 4096)

	gate, _ := newGateLoader(t)
	_, srv := testRouter(t, Config{
		MaxLoaded:     1,
		MaxQueueDepth: 2,
		LoadTimeout:   10 * time.Second,
	}, gate, entry)

	// Fill the 2 queue slots with 2 in-flight cold requests.
	started := make(chan struct{}, 2)
	done := make(chan int, 2)
	for range 2 {
		go func() {
			started <- struct{}{}
			resp := postJSON(t, srv, "/v1/chat/completions", chatBody("ext-queue", false))
			defer func() { _ = resp.Body.Close() }()
			done <- resp.StatusCode
		}()
	}
	<-started
	<-started

	// Wait until gate.Start has been entered and both waiters are queued.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if gate.startCount() == 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	// Give the second waiter a moment to enter the queue.
	time.Sleep(50 * time.Millisecond)

	// Third concurrent request exceeds MaxQueueDepth=2 -> HTTP 429.
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("ext-queue", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("3rd queued request status = %d, want 429; body=%s", resp.StatusCode, string(body))
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "queue_full" {
		t.Errorf("429 error code = %v, want queue_full", env.Error.Code)
	}

	gate.open()
	for range 2 {
		if st := <-done; st != http.StatusOK {
			t.Errorf("queued request status = %d, want 200", st)
		}
	}
}

// TestExternalExclusiveGPUAndIdleEviction verifies ExclusiveGPU reserves the
// entire usable VRAM of one GPU, preventing another GPU workload from sharing
// that GPU, and releases cleanly on idle TTL eviction.
func TestExternalExclusiveGPUAndIdleEviction(t *testing.T) {
	t.Parallel()

	ledger := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	a := newExternalAdapter(t, "excl-gpu-ext", config.ExternalEngineConfig{
		Backend: "cuda",
		Args:    []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--gpu", "${MAIN_GPU}"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	extEntry := newExternalEntry(t, "ext-excl-gpu", a, 6*testGib)
	extEntry.ExclusiveGPU = true
	extEntry.MemoryEstimate = &hwdetect.MemoryEstimate{WeightsBytes: 6 * testGib, TotalBytes: 8 * testGib}

	managedEntry := ledgerEntry(t, ledgerWorkload(t, "llama-coexist", "cuda", 6*testGib), &hwdetect.MemoryEstimate{
		WeightsBytes: 6 * testGib,
		TotalBytes:   8 * testGib,
	})

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 20 * time.Millisecond,
		IdleTTL:      120 * time.Millisecond,
		LoadTimeout:  5 * time.Second,
	}, loader, extEntry, managedEntry)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Load external ExclusiveGPU workload -> takes ALL 24 GiB usable VRAM on cuda:0.
	lExt, err := rt.sched.Acquire(ctx, extEntry)
	if err != nil {
		t.Fatalf("Acquire extEntry: %v", err)
	}
	if got := reservedBytesOf(t, ledger, "cuda:0"); got != 24*testGib {
		t.Errorf("cuda:0 reserved = %d, want full usable 24 GiB (%d)", got, uint64(24*testGib))
	}
	if got := reservedBytesOf(t, ledger, "cuda:1"); got != 0 {
		t.Errorf("cuda:1 reserved = %d, want 0", got)
	}

	// Verify ApplyPlacementToOptions passed --llmmgr-external-main-gpu 0 (and NO llama flags).
	wls := loader.startedWorkloads()
	if !hasArgPair(wls[0].Options.ExtraArgs, external.PlacementArgMainGPU, "0") {
		t.Errorf("external workload ExtraArgs = %v, want %s 0", wls[0].Options.ExtraArgs, external.PlacementArgMainGPU)
	}
	for _, arg := range wls[0].Options.ExtraArgs {
		if arg == "--main-gpu" || arg == "--split-mode" || arg == "--tensor-split" {
			t.Errorf("llama flag %q leaked into external workload ExtraArgs: %v", arg, wls[0].Options.ExtraArgs)
		}
	}

	// 2. Managed llama workload coexists by landing on cuda:1 (since cuda:0 is exclusively reserved).
	lMan, err := rt.sched.Acquire(ctx, managedEntry)
	if err != nil {
		t.Fatalf("Acquire managedEntry: %v", err)
	}
	if got := reservedBytesOf(t, ledger, "cuda:1"); got != 8*testGib {
		t.Errorf("cuda:1 reserved = %d, want 8 GiB", got)
	}
	wls = loader.startedWorkloads()
	if !hasArgPair(wls[1].Options.ExtraArgs, "--main-gpu", "1") {
		t.Errorf("managed workload ExtraArgs = %v, want --main-gpu 1", wls[1].Options.ExtraArgs)
	}

	// 3. Release both leases and verify IdleTTL evicts both slots cleanly and
	// frees all ledger reservations.
	lExt.Release()
	lMan.Release()

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		rt.sched.mu.Lock()
		nSlots := len(rt.sched.slots)
		rt.sched.mu.Unlock()
		if nSlots == 0 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	rt.sched.mu.Lock()
	nSlots := len(rt.sched.slots)
	rt.sched.mu.Unlock()
	if nSlots != 0 {
		t.Fatalf("slots remaining after IdleTTL = %d, want 0", nSlots)
	}
	assertLedgerClean(t, ledger)
}

// TestExternalExclusiveAllSchedulingAndActiveStreamProtection verifies:
//   - An ExclusiveAll external workload cannot coexist with any other resident
//     (it drains/evicts existing residents and waits until len(slots) == 0).
//   - Active streams on existing residents are NEVER killed during eviction
//     pressure; the ExclusiveAll workload waits for the stream to finish.
//   - While an ExclusiveAll slot is resident, a new managed workload cannot
//     coexist and must evict/drain the ExclusiveAll slot first.
//   - A demonstrably impossible ExclusiveAll workload on a tracked backend
//     fails fast without evicting healthy residents.
func TestExternalExclusiveAllSchedulingAndActiveStreamProtection(t *testing.T) {
	t.Parallel()

	ledger := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	managedEntry := ledgerEntry(t, ledgerWorkload(t, "llama-resident", "cuda", 4*testGib), &hwdetect.MemoryEstimate{
		WeightsBytes: 4 * testGib,
		TotalBytes:   6 * testGib,
	})

	a := newExternalAdapter(t, "excl-all-ext", config.ExternalEngineConfig{
		Backend: "cuda",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	exclEntry := newExternalEntry(t, "ext-excl-all", a, 4*testGib)
	exclEntry.ExclusiveAll = true
	exclEntry.ExclusiveGPU = true
	exclEntry.DisableTensorSplit = true
	exclEntry.MemoryEstimate = &hwdetect.MemoryEstimate{WeightsBytes: 4 * testGib, TotalBytes: 6 * testGib}

	// Impossible ExclusiveAll workload (needs 50 GiB on 2x24 GiB with tensor split disabled).
	impossibleEntry := newExternalEntry(t, "ext-excl-impossible", a, 50*testGib)
	impossibleEntry.ExclusiveAll = true
	impossibleEntry.DisableTensorSplit = true
	impossibleEntry.MemoryEstimate = &hwdetect.MemoryEstimate{WeightsBytes: 50 * testGib, TotalBytes: 50 * testGib}

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 30 * time.Millisecond,
		IdleTTL:      30 * time.Second,
		LoadTimeout:  5 * time.Second,
	}, loader, managedEntry, exclEntry, impossibleEntry)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Start managed workload and hold an active stream lease on it.
	lMan, err := rt.sched.Acquire(ctx, managedEntry)
	if err != nil {
		t.Fatalf("Acquire managedEntry: %v", err)
	}

	// Wait past MinResidency so managedEntry is eligible to drain.
	time.Sleep(50 * time.Millisecond)

	// 2. Demonstrably impossible ExclusiveAll workload fails fast WITHOUT
	//    evicting or draining the healthy managed resident.
	if _, err := rt.sched.Acquire(ctx, impossibleEntry); !errors.Is(err, ErrPlacementImpossible) {
		t.Fatalf("impossible ExclusiveAll err = %v, want ErrPlacementImpossible", err)
	}
	rt.sched.mu.Lock()
	manSlot := rt.sched.slots[managedEntry.Workload.ResidencyKey()]
	if manSlot == nil || manSlot.state != slotReady || manSlot.draining {
		t.Fatalf("managed resident disturbed by impossible ExclusiveAll: %+v", manSlot)
	}
	rt.sched.mu.Unlock()

	// 3. Acquire ExclusiveAll workload while managed stream is still active.
	exclReady := make(chan *Lease, 1)
	exclErr := make(chan error, 1)
	go func() {
		l, err := rt.sched.Acquire(ctx, exclEntry)
		if err != nil {
			exclErr <- err
			return
		}
		exclReady <- l
	}()

	// Wait until managed slot is marked draining.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		rt.sched.mu.Lock()
		sl := rt.sched.slots[managedEntry.Workload.ResidencyKey()]
		draining := sl != nil && sl.draining
		nSlots := len(rt.sched.slots)
		rt.sched.mu.Unlock()
		if nSlots > 1 {
			t.Fatalf("ExclusiveAll started while managed slot still present (slots=%d)", nSlots)
		}
		if draining {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Confirm active stream is still protected: ExclusiveAll must NOT have started yet.
	select {
	case <-exclReady:
		t.Fatal("ExclusiveAll acquired while managed active stream was still held")
	case err := <-exclErr:
		t.Fatalf("ExclusiveAll failed while waiting for drain: %v", err)
	case <-time.After(80 * time.Millisecond):
	}
	if loader.startCount() != 1 {
		t.Fatalf("loader starts = %d while active stream held, want 1", loader.startCount())
	}

	// 4. Release the active managed stream -> managed slot drains & stops, then
	//    ExclusiveAll starts alone.
	lMan.Release()
	var lExcl *Lease
	select {
	case lExcl = <-exclReady:
	case err := <-exclErr:
		t.Fatalf("Acquire exclEntry: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for ExclusiveAll after managed stream drained")
	}

	rt.sched.mu.Lock()
	if len(rt.sched.slots) != 1 {
		t.Fatalf("slots while ExclusiveAll active = %d, want 1", len(rt.sched.slots))
	}
	if !rt.sched.hasExclusiveSlotLocked() {
		t.Error("hasExclusiveSlotLocked() = false while ExclusiveAll slot is resident")
	}
	rt.sched.mu.Unlock()

	// 5. Now request managedEntry again while lExcl is still held -> managedEntry
	//    must wait for lExcl to release (cannot coexist with ExclusiveAll even
	//    though cuda:1 is free and MaxLoaded=2!).
	time.Sleep(50 * time.Millisecond) // past MinResidency
	manReady := make(chan *Lease, 1)
	manErr := make(chan error, 1)
	go func() {
		l, err := rt.sched.Acquire(ctx, managedEntry)
		if err != nil {
			manErr <- err
			return
		}
		manReady <- l
	}()

	select {
	case <-manReady:
		t.Fatal("managed workload coexisted with active ExclusiveAll slot")
	case err := <-manErr:
		t.Fatalf("managed workload failed while waiting for ExclusiveAll: %v", err)
	case <-time.After(80 * time.Millisecond):
	}

	// Release ExclusiveAll lease -> ExclusiveAll stops, managed loads cleanly.
	lExcl.Release()
	select {
	case lMan2 := <-manReady:
		lMan2.Release()
	case err := <-manErr:
		t.Fatalf("Acquire managedEntry after ExclusiveAll: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for managedEntry after ExclusiveAll released")
	}

	if err := rt.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// TestExternalUntrackedBackendExclusiveWithManagedLedger verifies that an
// external engine using a backend NOT tracked by the ResourceLedger (e.g.
// vulkan on a CUDA-only ledger) runs exclusively via ExclusiveAll without
// disabling or corrupting managed-engine VRAM ledger accounting.
func TestExternalUntrackedBackendExclusiveWithManagedLedger(t *testing.T) {
	t.Parallel()

	// Ledger tracks host-ram and cuda:0 ONLY (no vulkan device).
	ledger := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
	)

	managedEntry := ledgerEntry(t, ledgerWorkload(t, "llama-cuda", "cuda", 6*testGib), &hwdetect.MemoryEstimate{
		WeightsBytes: 6 * testGib,
		TotalBytes:   8 * testGib,
	})

	vulkanAdapter := newExternalAdapter(t, "ext-vulkan", config.ExternalEngineConfig{
		Backend: "vulkan",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	vulkanEntry := newExternalEntry(t, "ext-vulkan-model", vulkanAdapter, 4*testGib)
	vulkanEntry.ExclusiveAll = true

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 20 * time.Millisecond,
		IdleTTL:      30 * time.Second,
		LoadTimeout:  5 * time.Second,
	}, loader, managedEntry, vulkanEntry)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Managed CUDA engine runs with full ledger VRAM accounting.
	lMan1, err := rt.sched.Acquire(ctx, managedEntry)
	if err != nil {
		t.Fatalf("Acquire managedEntry 1: %v", err)
	}
	if got := reservedBytesOf(t, ledger, "cuda:0"); got != 8*testGib {
		t.Fatalf("cuda:0 reserved = %d, want 8 GiB", got)
	}
	lMan1.Release()
	time.Sleep(40 * time.Millisecond) // past MinResidency

	// 2. Untracked-backend external vulkan engine (ExclusiveAll) evicts the idle
	//    managed CUDA slot and runs exclusively without a ledger reservation.
	lVulk, err := rt.sched.Acquire(ctx, vulkanEntry)
	if err != nil {
		t.Fatalf("Acquire vulkanEntry: %v", err)
	}
	// Managed slot's VRAM reservation must be completely freed and ledger clean.
	assertLedgerClean(t, ledger)

	rt.sched.mu.Lock()
	if len(rt.sched.slots) != 1 {
		t.Fatalf("slots during untracked exclusive = %d, want 1", len(rt.sched.slots))
	}
	vulkSlot := rt.sched.slots[vulkanEntry.Workload.ResidencyKey()]
	if vulkSlot == nil || !vulkSlot.exclusiveAll || vulkSlot.reservation != nil {
		t.Fatalf("unexpected vulkan slot state: %+v", vulkSlot)
	}
	rt.sched.mu.Unlock()

	lVulk.Release()
	time.Sleep(40 * time.Millisecond) // past MinResidency

	// 3. Managed CUDA engine returns: cleanly evicts the unreserved exclusive
	//    vulkan slot (no nil-pointer panic!) and re-books 8 GiB on cuda:0.
	lMan2, err := rt.sched.Acquire(ctx, managedEntry)
	if err != nil {
		t.Fatalf("Acquire managedEntry 2: %v", err)
	}
	if got := reservedBytesOf(t, ledger, "cuda:0"); got != 8*testGib {
		t.Fatalf("cuda:0 reserved after return = %d, want 8 GiB", got)
	}
	lMan2.Release()

	if err := rt.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// TestExternalReloadCatalogKeepsActiveStreamAlive verifies that ReloadCatalog
// atomically swaps in an updated external engine config (new Engine.Digest ->
// new ResidencyKey) while keeping active streams on the previous resident
// undisturbed and routing new requests to the updated external config.
func TestExternalReloadCatalogKeepsActiveStreamAlive(t *testing.T) {
	t.Parallel()

	streamStarted := make(chan struct{})
	releaseStream := make(chan struct{})
	upstreamV1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"version\":\"v1-part1\"}\n\n")
		flusher.Flush()
		close(streamStarted)
		<-releaseStream
		_, _ = io.WriteString(w, "data: {\"version\":\"v1-part2\"}\n\n")
		flusher.Flush()
	}))
	t.Cleanup(upstreamV1.Close)

	upstreamV2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"version":"v2"}`)
	}))
	t.Cleanup(upstreamV2.Close)

	a1 := newExternalAdapter(t, "reload-ext", config.ExternalEngineConfig{
		Args: []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--rev", "1"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	a2 := newExternalAdapter(t, "reload-ext", config.ExternalEngineConfig{
		Args: []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--rev", "2"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})

	entryV1 := newExternalEntry(t, "ext-reload", a1, 4096)
	entryV2 := newExternalEntry(t, "ext-reload", a2, 4096)
	if entryV1.Workload.ResidencyKey() == entryV2.Workload.ResidencyKey() {
		t.Fatal("updated external config produced identical ResidencyKey")
	}

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	loader.endpoints[entryV1.Workload.ResidencyKey()] = upstreamV1.URL
	loader.endpoints[entryV2.Workload.ResidencyKey()] = upstreamV2.URL

	rt, srv := testRouter(t, Config{MaxLoaded: 2, MinResidency: 10 * time.Millisecond}, loader, entryV1)

	// Start a live SSE stream against v1.
	streamDone := make(chan string, 1)
	streamErr := make(chan error, 1)
	go func() {
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody("ext-reload", true))
		defer func() { _ = resp.Body.Close() }()
		b, err := io.ReadAll(resp.Body)
		if err != nil {
			streamErr <- err
			return
		}
		streamDone <- string(b)
	}()

	select {
	case <-streamStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for v1 stream to start")
	}

	// Reload catalog with v2 external config while v1 stream is still active.
	if err := rt.ReloadCatalog(entryV2); err != nil {
		t.Fatalf("ReloadCatalog: %v", err)
	}

	// New request routes to v2 immediately while v1 stream is still open!
	st, body := nativePost(t, srv, "/v1/chat/completions", chatBody("ext-reload", false), nil)
	if st != http.StatusOK || !strings.Contains(body, `"version":"v2"`) {
		t.Fatalf("post-reload request = (%d, %q), want (200, v2)", st, body)
	}

	// Release v1 stream and verify it completed intact with both chunks.
	close(releaseStream)
	select {
	case err := <-streamErr:
		t.Fatalf("v1 stream failed after reload: %v", err)
	case streamBody := <-streamDone:
		if !strings.Contains(streamBody, "v1-part1") || !strings.Contains(streamBody, "v1-part2") {
			t.Errorf("v1 stream body = %q, want both v1-part1 and v1-part2", streamBody)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for v1 stream to finish")
	}
}

// TestExternalPlacementTranslationAndDisableTensorSplit verifies:
//   - ApplyPlacementToOptions for external adapters emits only internal
//     external placement directives (never llama.cpp flags) and never mutates
//     base options.
//   - DisableTensorSplit prevents falling back to multi-GPU splitting under
//     both PolicySingleFirst and PolicyTensorSplit.
//   - AllowedGPUs intersection in waitGroup.placementRequest respects both
//     entry-level and config-level filters, reporting ErrPlacementImpossible
//     when their intersection is empty.
//   - HostOverheadBytes propagates into PlacementRequest.
func TestExternalPlacementTranslationAndDisableTensorSplit(t *testing.T) {
	t.Parallel()

	adapterName := external.AdapterName("custom-gpu")
	cpuPlan := PlacementPlan{Backend: "cpu", Policy: PolicyCPUOnly}
	singlePlan := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicySingleFirst,
		GPUs:    []DeviceSplit{{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 10 * testGib, WeightRatio: 1.0}},
	}
	multiPlan := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicyTensorSplit,
		GPUs: []DeviceSplit{
			{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 12 * testGib, WeightRatio: 0.5},
			{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 12 * testGib, WeightRatio: 0.5},
		},
	}

	// 0 GPUs -> unchanged options, no llama flags, GPULayers untouched.
	base := adapters.RuntimeOptions{ExtraArgs: []string{"--draft-model", "/tmp/d.gguf"}}
	outCPU, err := ApplyPlacementToOptions(adapterName, base, cpuPlan)
	if err != nil {
		t.Fatalf("ApplyPlacementToOptions(external cpu): %v", err)
	}
	if outCPU.GPULayers != nil {
		t.Errorf("external cpu set GPULayers = %v, want nil", *outCPU.GPULayers)
	}
	if !slices.Equal(outCPU.ExtraArgs, base.ExtraArgs) {
		t.Errorf("external cpu ExtraArgs = %v, want %v", outCPU.ExtraArgs, base.ExtraArgs)
	}

	// 1 GPU -> PlacementArgMainGPU only.
	outSingle, err := ApplyPlacementToOptions(adapterName, base, singlePlan)
	if err != nil {
		t.Fatalf("ApplyPlacementToOptions(external single): %v", err)
	}
	if !hasArgPair(outSingle.ExtraArgs, external.PlacementArgMainGPU, "1") {
		t.Errorf("external single ExtraArgs = %v, want %s 1", outSingle.ExtraArgs, external.PlacementArgMainGPU)
	}
	if slices.Contains(outSingle.ExtraArgs, external.PlacementArgTensorSplit) ||
		slices.Contains(outSingle.ExtraArgs, "--main-gpu") ||
		slices.Contains(outSingle.ExtraArgs, "--split-mode") {
		t.Errorf("unexpected flags in external single ExtraArgs: %v", outSingle.ExtraArgs)
	}
	// Base slice must never be mutated.
	if len(base.ExtraArgs) != 2 {
		t.Errorf("base ExtraArgs mutated: %v", base.ExtraArgs)
	}

	// Multi-GPU -> PlacementArgMainGPU + PlacementArgTensorSplit.
	outMulti, err := ApplyPlacementToOptions(adapterName, adapters.RuntimeOptions{}, multiPlan)
	if err != nil {
		t.Fatalf("ApplyPlacementToOptions(external multi): %v", err)
	}
	if !hasArgPair(outMulti.ExtraArgs, external.PlacementArgMainGPU, "0") ||
		!hasArgPair(outMulti.ExtraArgs, external.PlacementArgTensorSplit, "0.50,0.50") {
		t.Errorf("external multi ExtraArgs = %v, want %s 0 %s 0.50,0.50",
			outMulti.ExtraArgs, external.PlacementArgMainGPU, external.PlacementArgTensorSplit)
	}
	for _, forbidden := range []string{"--main-gpu", "--split-mode", "--tensor-split"} {
		if slices.Contains(outMulti.ExtraArgs, forbidden) {
			t.Errorf("llama flag %q leaked into external multi ExtraArgs: %v", forbidden, outMulti.ExtraArgs)
		}
	}

	// DisableTensorSplit tests against 2x24 GiB ledger.
	ledger := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)
	// 10 GiB fits on single GPU even when PolicyTensorSplit is configured if DisableTensorSplit=true.
	pFit, err := PlanPlacement(ledger, PlacementRequest{
		Backend:            "cuda",
		Estimate:           est(10 * testGib),
		Policy:             PolicyTensorSplit,
		DisableTensorSplit: true,
	})
	if err != nil || len(pFit.GPUs) != 1 {
		t.Fatalf("single-GPU fit with DisableTensorSplit = (%+v, %v), want 1 GPU", pFit, err)
	}
	// 36 GiB requires 2 GPUs -> must fail with ErrPlacementImpossible when DisableTensorSplit=true.
	_, err = PlanPlacement(ledger, PlacementRequest{
		Backend:            "cuda",
		Estimate:           est(36 * testGib),
		Policy:             PolicySingleFirst,
		DisableTensorSplit: true,
	})
	if !errors.Is(err, ErrPlacementImpossible) || !strings.Contains(err.Error(), "tensor splitting disabled") {
		t.Errorf("36 GiB with DisableTensorSplit err = %v, want ErrPlacementImpossible (tensor splitting disabled)", err)
	}

	// waitGroup.placementRequest: AllowedGPUs intersection & HostOverheadBytes.
	wg := &waitGroup{
		workload:           ledgerWorkload(t, "wg-test", "cuda", 4*testGib),
		estimate:           est(6 * testGib),
		exclusiveGPU:       true,
		disableTensorSplit: true,
		allowedGPUs:        []int{0, 1},
		hostOverheadBytes:  512 << 20,
	}
	reqInter := wg.placementRequest(Config{PlacementPolicy: PolicySingleFirst, AllowedGPUs: []int{1, 2}})
	if !reqInter.ExclusiveGPU || !reqInter.DisableTensorSplit || reqInter.HostOverheadBytes != 512<<20 {
		t.Errorf("placementRequest fields = %+v, want ExclusiveGPU/DisableTensorSplit/HostOverheadBytes set", reqInter)
	}
	if !slices.Equal(reqInter.AllowedGPUs, []int{1}) {
		t.Errorf("intersected AllowedGPUs = %v, want [1]", reqInter.AllowedGPUs)
	}
	planInter, err := PlanPlacement(ledger, reqInter)
	if err != nil || len(planInter.GPUs) != 1 || planInter.GPUs[0].GPUIndex != 1 {
		t.Fatalf("intersected placement = (%+v, %v), want cuda:1", planInter, err)
	}

	// Empty intersection must NOT drop the filter; it must report ErrPlacementImpossible.
	wgDisjoint := &waitGroup{
		workload:    ledgerWorkload(t, "wg-disjoint", "cuda", 4*testGib),
		estimate:    est(6 * testGib),
		allowedGPUs: []int{0},
	}
	reqDisjoint := wgDisjoint.placementRequest(Config{PlacementPolicy: PolicySingleFirst, AllowedGPUs: []int{1}})
	if _, err := PlanPlacement(ledger, reqDisjoint); !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("disjoint AllowedGPUs placement err = %v, want ErrPlacementImpossible", err)
	}
}

// TestExternalSafetensorsVisionAdvertised verifies visionAdvertised returns
// true for provisioned safetensors entries with SupportsVision, while keeping
// GGUF mmproj and AudioOnlyProjector behavior intact.
func TestExternalSafetensorsVisionAdvertised(t *testing.T) {
	t.Parallel()

	visionExt := newExternalAdapter(t, "vlm-safetensors", config.ExternalEngineConfig{
		Formats: []string{"safetensors"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Vision:          true,
		},
	})
	stVision := newExternalEntry(t, "vlm/safetensors", visionExt, 4096)
	if !visionAdvertised(stVision) {
		t.Error("visionAdvertised(safetensors + SupportsVision) = false, want true")
	}

	stUnprovisioned := stVision
	stUnprovisioned.Provisioned = false
	if visionAdvertised(stUnprovisioned) {
		t.Error("visionAdvertised(unprovisioned safetensors) = true, want false")
	}

	// GGUF without mmproj must NOT advertise vision even when engine supports vision.
	ggufVisionExt := newExternalAdapter(t, "vlm-gguf", config.ExternalEngineConfig{
		Formats: []string{"gguf"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Vision:          true,
		},
	})
	ggufNoMMProj := newExternalEntry(t, "vlm/gguf-no-mmproj", ggufVisionExt, 4096)
	if visionAdvertised(ggufNoMMProj) {
		t.Error("visionAdvertised(gguf without mmproj) = true, want false")
	}

	// GGUF with mmproj advertises vision unless AudioOnlyProjector is set.
	ggufWithMMProj := ggufNoMMProj
	ggufWithMMProj.Workload.Members = append(ggufWithMMProj.Workload.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/vlm/mmproj.gguf",
		Size:         1024,
		SHA256:       strings.Repeat("d", 64),
	})
	if !visionAdvertised(ggufWithMMProj) {
		t.Error("visionAdvertised(gguf with mmproj) = false, want true")
	}
	ggufAudioOnly := ggufWithMMProj
	ggufAudioOnly.AudioOnlyProjector = true
	if visionAdvertised(ggufAudioOnly) {
		t.Error("visionAdvertised(gguf AudioOnlyProjector) = true, want false")
	}

	// Non-external (e.g. managed mistral.rs) safetensors models MUST NOT
	// falsely advertise vision solely from Capabilities.SupportsVision=true.
	managedSafetensors := stVision
	managedSafetensors.PublicID = "managed/mistralrs-safetensors"
	managedSafetensors.Adapter = mistralrs.NewAdapter(nil)
	managedSafetensors.Workload.Engine.Adapter = mistralrs.AdapterName
	managedSafetensors.Workload.Engine.Origin = ""
	managedSafetensors.Workload.Engine.Linkage = ""
	managedSafetensors.Capabilities.SupportsVision = true
	if visionAdvertised(managedSafetensors) {
		t.Error("visionAdvertised(non-external safetensors + SupportsVision) = true, want false")
	}

	// Verify GET /v1/models advertises multimodal + image input modality for
	// safetensors vision external entries, and omits them for managed
	// safetensors entries without mmproj.
	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	_, srv := testRouter(t, Config{}, loader, stVision, managedSafetensors)
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	var list modelsResponseJSON
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	if len(list.Data) != 2 {
		t.Fatalf("/v1/models count = %d, want 2", len(list.Data))
	}
	byID := map[string]modelEntryJSON{}
	for _, item := range list.Data {
		byID[item.ID] = item
	}
	mExt := byID[stVision.PublicID]
	if !slices.Contains(mExt.Capabilities, "multimodal") {
		t.Errorf("external capabilities = %v, want multimodal", mExt.Capabilities)
	}
	if mExt.Architecture == nil || !slices.Contains(mExt.Architecture.InputModalities, "image") {
		t.Errorf("external architecture = %+v, want image input modality", mExt.Architecture)
	}
	mMan := byID[managedSafetensors.PublicID]
	if slices.Contains(mMan.Capabilities, "multimodal") {
		t.Errorf("managed safetensors capabilities = %v, must not advertise multimodal", mMan.Capabilities)
	}
	if mMan.Architecture != nil && slices.Contains(mMan.Architecture.InputModalities, "image") {
		t.Errorf("managed safetensors architecture = %+v, must not advertise image input modality", mMan.Architecture)
	}
}

// TestExternalMixedManagedCoexistence verifies a non-exclusive external GPU
// workload and a managed llama-server GPU workload coexist safely on a shared
// ResourceLedger with zero double-booking and distinct adapter placement flags.
func TestExternalMixedManagedCoexistence(t *testing.T) {
	t.Parallel()

	ledger := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	managedEntry := ledgerEntry(t, ledgerWorkload(t, "llama-co", "cuda", 8*testGib), &hwdetect.MemoryEstimate{
		WeightsBytes: 8 * testGib,
		TotalBytes:   10 * testGib,
	})
	managedEntry.Workload.Engine.Adapter = llama.AdapterName

	extAdapter := newExternalAdapter(t, "coexist-ext", config.ExternalEngineConfig{
		Backend: "cuda",
		Args:    []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--gpu", "${MAIN_GPU}"},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	extEntry := newExternalEntry(t, "ext-co", extAdapter, 8*testGib)
	extEntry.DisableTensorSplit = true
	extEntry.MemoryEstimate = &hwdetect.MemoryEstimate{WeightsBytes: 8 * testGib, TotalBytes: 10 * testGib}

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 20 * time.Millisecond,
		IdleTTL:      30 * time.Second,
		LoadTimeout:  5 * time.Second,
	}, loader, managedEntry, extEntry)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	lMan, err := rt.sched.Acquire(ctx, managedEntry)
	if err != nil {
		t.Fatalf("Acquire managed: %v", err)
	}
	lExt, err := rt.sched.Acquire(ctx, extEntry)
	if err != nil {
		t.Fatalf("Acquire external: %v", err)
	}

	// Both 10 GiB workloads pack cleanly onto cuda:0 (20 GiB <= 24 GiB usable).
	if got := reservedBytesOf(t, ledger, "cuda:0"); got != 20*testGib {
		t.Errorf("cuda:0 reserved = %d, want 20 GiB", got)
	}
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant violated: %v", err)
	}

	wls := loader.startedWorkloads()
	if len(wls) != 2 {
		t.Fatalf("started workloads = %d, want 2", len(wls))
	}
	if !hasArgPair(wls[0].Options.ExtraArgs, "--main-gpu", "0") {
		t.Errorf("llama workload ExtraArgs = %v, want --main-gpu 0", wls[0].Options.ExtraArgs)
	}
	if !hasArgPair(wls[1].Options.ExtraArgs, external.PlacementArgMainGPU, "0") {
		t.Errorf("external workload ExtraArgs = %v, want %s 0", wls[1].Options.ExtraArgs, external.PlacementArgMainGPU)
	}

	lMan.Release()
	lExt.Release()
	if err := rt.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// TestExternalExclusiveGPUPromotedToExclusiveAllWhenLedgerNil verifies that
// when Config.Ledger is nil (slot-count mode), an ExclusiveGPU entry is
// promoted to host-wide ExclusiveAll: it drains/evicts all other resident
// slots before starting, and blocks other workloads from co-residing while
// resident even when MaxLoaded > 1.
func TestExternalExclusiveGPUPromotedToExclusiveAllWhenLedgerNil(t *testing.T) {
	t.Parallel()

	regularAdapter := newExternalAdapter(t, "nil-ledger-reg", config.ExternalEngineConfig{
		Backend:      "cuda",
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	})
	regularEntry := newExternalEntry(t, "reg-model", regularAdapter, 4*testGib)

	exclAdapter := newExternalAdapter(t, "nil-ledger-excl-gpu", config.ExternalEngineConfig{
		Backend:      "cuda",
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	})
	exclGPUEntry := newExternalEntry(t, "excl-gpu-model", exclAdapter, 4*testGib)
	exclGPUEntry.ExclusiveGPU = true
	exclGPUEntry.ExclusiveAll = false

	loader := newWorkloadCapturingLoader(t, fake.LoaderConfig{}, "")
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       nil,
		MinResidency: 25 * time.Millisecond,
		IdleTTL:      30 * time.Second,
		LoadTimeout:  5 * time.Second,
	}, loader, regularEntry, exclGPUEntry)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Load regular entry and hold an active lease past MinResidency.
	lReg1, err := rt.sched.Acquire(ctx, regularEntry)
	if err != nil {
		t.Fatalf("Acquire regularEntry 1: %v", err)
	}
	time.Sleep(40 * time.Millisecond)

	// 2. Request ExclusiveGPU entry while regularEntry is active -> MUST drain
	//    regularEntry and wait (never coexist despite MaxLoaded=2 and Ledger=nil).
	exclReady := make(chan *Lease, 1)
	exclErr := make(chan error, 1)
	go func() {
		l, aerr := rt.sched.Acquire(ctx, exclGPUEntry)
		if aerr != nil {
			exclErr <- aerr
			return
		}
		exclReady <- l
	}()

	select {
	case <-exclReady:
		t.Fatal("ExclusiveGPU coexisted with active regular slot when Ledger == nil")
	case err := <-exclErr:
		t.Fatalf("ExclusiveGPU failed while waiting for regular drain: %v", err)
	case <-time.After(80 * time.Millisecond):
	}
	if loader.startCount() != 1 {
		t.Fatalf("loader starts = %d while regular lease active, want 1", loader.startCount())
	}

	// Release regular lease -> regular slot drains & stops, then ExclusiveGPU loads alone.
	lReg1.Release()
	var lExcl *Lease
	select {
	case lExcl = <-exclReady:
	case err := <-exclErr:
		t.Fatalf("Acquire exclGPUEntry: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for ExclusiveGPU after regular slot drained")
	}

	rt.sched.mu.Lock()
	if len(rt.sched.slots) != 1 {
		t.Fatalf("slots while ExclusiveGPU active (Ledger=nil) = %d, want 1", len(rt.sched.slots))
	}
	if !rt.sched.hasExclusiveSlotLocked() {
		t.Error("hasExclusiveSlotLocked() = false for promoted ExclusiveGPU slot when Ledger == nil")
	}
	rt.sched.mu.Unlock()

	// 3. While ExclusiveGPU is active, regularEntry MUST NOT co-reside despite MaxLoaded=2.
	time.Sleep(40 * time.Millisecond)
	regReady := make(chan *Lease, 1)
	regErr := make(chan error, 1)
	go func() {
		l, aerr := rt.sched.Acquire(ctx, regularEntry)
		if aerr != nil {
			regErr <- aerr
			return
		}
		regReady <- l
	}()

	select {
	case <-regReady:
		t.Fatal("regular workload coexisted with active ExclusiveGPU slot when Ledger == nil")
	case err := <-regErr:
		t.Fatalf("regular workload failed while waiting for ExclusiveGPU drain: %v", err)
	case <-time.After(80 * time.Millisecond):
	}

	// Release ExclusiveGPU -> evicts cleanly and regularEntry loads.
	lExcl.Release()
	select {
	case lReg2 := <-regReady:
		lReg2.Release()
	case err := <-regErr:
		t.Fatalf("Acquire regularEntry after ExclusiveGPU: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for regularEntry after ExclusiveGPU released")
	}
}

// TestPlacementTensorSplitFormattingValidation verifies ApplyPlacementToOptions
// always emits valid strictly positive tensor_split strings (never "0.00") and
// rejects invalid weight ratios or negative GPU indices.
func TestPlacementTensorSplitFormattingValidation(t *testing.T) {
	t.Parallel()

	tinyPlan := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicyTensorSplit,
		GPUs: []DeviceSplit{
			{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 24 * testGib, WeightRatio: 0.996},
			{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 100 << 20, WeightRatio: 0.004},
		},
	}

	for _, tc := range []struct {
		adapter string
		flag    string
	}{
		{external.AdapterName("tiny-split"), external.PlacementArgTensorSplit},
		{llama.AdapterName, "--tensor-split"},
	} {
		out, err := ApplyPlacementToOptions(tc.adapter, adapters.RuntimeOptions{}, tinyPlan)
		if err != nil {
			t.Fatalf("ApplyPlacementToOptions(%q, tinyPlan): %v", tc.adapter, err)
		}
		if !hasArgPair(out.ExtraArgs, tc.flag, "1.00,0.004") {
			t.Errorf("%q ExtraArgs = %v, want %s 1.00,0.004 (strictly positive, never 0.00)", tc.adapter, out.ExtraArgs, tc.flag)
		}
	}

	badRatios := []float64{0, -0.25, math.NaN(), math.Inf(1), math.Inf(-1)}
	for _, r := range badRatios {
		badPlan := PlacementPlan{
			Backend: "cuda",
			Policy:  PolicyTensorSplit,
			GPUs: []DeviceSplit{
				{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 12 * testGib, WeightRatio: 0.5},
				{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 12 * testGib, WeightRatio: r},
			},
		}
		if _, err := ApplyPlacementToOptions(external.AdapterName("bad-split"), adapters.RuntimeOptions{}, badPlan); err == nil {
			t.Errorf("external ApplyPlacementToOptions accepted invalid WeightRatio=%v, want error", r)
		}
		if _, err := ApplyPlacementToOptions(llama.AdapterName, adapters.RuntimeOptions{}, badPlan); err == nil {
			t.Errorf("llama ApplyPlacementToOptions accepted invalid WeightRatio=%v, want error", r)
		}
	}

	negGPUPlan := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicySingleFirst,
		GPUs:    []DeviceSplit{{Device: "cuda:-1", GPUIndex: -1, VRAMBytes: 12 * testGib, WeightRatio: 1.0}},
	}
	if _, err := ApplyPlacementToOptions(external.AdapterName("neg-gpu"), adapters.RuntimeOptions{}, negGPUPlan); err == nil {
		t.Error("external ApplyPlacementToOptions accepted negative GPUIndex=-1, want error")
	}
}
