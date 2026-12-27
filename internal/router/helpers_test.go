package router

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/store"
)

// newTestWorkload returns a valid fake-engine workload. The model set digest
// is derived deterministically from the workload id (SHA-256 hex), so
// different ids yield distinct residency keys.
func newTestWorkload(t *testing.T, id, publicID string) adapters.Workload {
	t.Helper()
	sum := sha256.Sum256([]byte("model-set:" + id))
	return adapters.Workload{
		ID: id,
		ModelSet: store.ModelSet{
			SetDigest: hex.EncodeToString(sum[:]),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/" + id,
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: id + ".gguf",
			AbsPath:      "/models/" + id + "/" + id + ".gguf",
			Size:         4096,
			SHA256:       strings.Repeat("a", 64),
		}},
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("b", 64),
			ExecutablePath:         "/usr/bin/fake-engine",
			Name:                   "fake",
			Variant:                "test",
			Version:                "v1",
			Adapter:                "fake",
			AdapterVersion:         1,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil,
		},
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: publicID,
	}
}

// recordingLoader wraps a fake loader and records every Start call: the
// number of starts, the started handles in order, and the Start errors.
type recordingLoader struct {
	inner adapters.WorkloadLoader

	mu      sync.Mutex
	starts  int
	handles []adapters.ProcessHandle
	errs    []error
}

func newRecordingLoader(t *testing.T, cfg fake.LoaderConfig) (*recordingLoader, *fake.Loader) {
	t.Helper()
	inner, err := fake.NewLoader(cfg)
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })
	return &recordingLoader{inner: inner}, inner
}

// Start implements adapters.WorkloadLoader.
func (l *recordingLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	h, err := l.inner.Start(ctx, w)
	l.mu.Lock()
	l.starts++
	l.errs = append(l.errs, err)
	if h != nil {
		l.handles = append(l.handles, h)
	}
	l.mu.Unlock()
	return h, err
}

func (l *recordingLoader) startCount() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.starts
}

func (l *recordingLoader) handle(i int) *fake.FakeHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	if i >= len(l.handles) {
		return nil
	}
	h, ok := l.handles[i].(*fake.FakeHandle)
	if !ok {
		return nil
	}
	return h
}

func (l *recordingLoader) lastErr() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.errs) == 0 {
		return nil
	}
	return l.errs[len(l.errs)-1]
}

// gateLoader blocks every Start until its gate channel is closed.
type gateLoader struct {
	inner *fake.Loader

	mu     sync.Mutex
	starts int
	gate   chan struct{}
}

func newGateLoader(t *testing.T) (*gateLoader, *fake.Loader) {
	t.Helper()
	inner, err := fake.NewLoader(fake.LoaderConfig{})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })
	g := &gateLoader{inner: inner, gate: make(chan struct{})}
	return g, inner
}

// Start implements adapters.WorkloadLoader: it records entry (so tests can
// observe that a load was ATTEMPTED), then blocks on the gate before
// delegating to the fake loader.
func (g *gateLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	g.mu.Lock()
	g.starts++
	g.mu.Unlock()
	<-g.gate
	h, err := g.inner.Start(ctx, w)
	return h, err
}

func (g *gateLoader) open() { close(g.gate) }

func (g *gateLoader) startCount() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.starts
}

// testRouter builds a router over the given loader with loopback binding.
func testRouter(t *testing.T, cfg Config, loader adapters.WorkloadLoader, entries ...CatalogEntry) (*Router, *httptest.Server) {
	t.Helper()
	catalog, err := NewCatalog(entries...)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	if cfg.Host == "" {
		cfg.Host = "127.0.0.1"
	}
	rt, err := NewRouter(cfg, catalog, loader)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	srv := httptest.NewServer(rt.Handler())
	t.Cleanup(srv.Close)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = rt.Close(ctx)
	})
	return rt, srv
}

// Keep the fake engine's port reserved. Closing its listener would let a
// parallel test reuse the address before the router attempts the dial.
// The replacement may get this same port once the old handle stops.
func refuseResidentConnections(rt *Router, handle *fake.FakeHandle) {
	address := strings.TrimPrefix(handle.Server().URL(), "http://")
	dial := rt.transport.DialContext
	rt.transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		if addr == address && handle.State() == adapters.StateReady {
			return nil, &net.OpError{Op: "dial", Net: network, Err: syscall.ECONNREFUSED}
		}
		return dial(ctx, network, addr)
	}
}

// errorEnvelope is the parsed OpenAI error shape for assertions.
type errorEnvelope struct {
	Error struct {
		Message string  `json:"message"`
		Type    string  `json:"type"`
		Param   *string `json:"param"`
		Code    *string `json:"code"`
	} `json:"error"`
}

// postJSON POSTs body to the test server path and returns the response.
func postJSON(t *testing.T, srv *httptest.Server, path, body string) *http.Response {
	t.Helper()
	resp, err := srv.Client().Post(srv.URL+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	return resp
}

// decodeError parses an OpenAI error envelope from a response body.
func decodeError(t *testing.T, body []byte) errorEnvelope {
	t.Helper()
	var env errorEnvelope
	if err := json.Unmarshal(body, &env); err != nil {
		t.Fatalf("decode error envelope %q: %v", string(body), err)
	}
	return env
}

// chatBody builds a chat completions request body.
func chatBody(model string, stream bool) string {
	return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":16,"stream":%v}`, model, stream)
}
