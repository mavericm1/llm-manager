package router

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

func BenchmarkExtractModelSmall(b *testing.B) {
	body := []byte(`{"model":"unsloth/Qwen3-32B-GGUF:q4_k_m","stream":true,"messages":[{"role":"user","content":"hello world"}]}`)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		m, err := extractModel(body)
		if err != nil || m.id == "" {
			b.Fatalf("extractModel failed: %v", err)
		}
	}
}

func BenchmarkExtractModelVision4MB(b *testing.B) {
	var buf bytes.Buffer
	buf.WriteString(`{"model":"unsloth/Qwen3-VL-8B-GGUF:q4_k_m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,`)
	buf.Write(bytes.Repeat([]byte("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"), (4<<20)/32))
	buf.WriteString(`"}}]}]}`)
	body := buf.Bytes()
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		m, err := extractModel(body)
		if err != nil || m.id == "" {
			b.Fatalf("extractModel failed: %v", err)
		}
	}
}

func benchCatalogEntries(n int) []CatalogEntry {
	entries := make([]CatalogEntry, n)
	for i := range n {
		id := fmt.Sprintf("org/model-%03d:q4_k_m", n-1-i)
		entries[i] = CatalogEntry{
			PublicID:    id,
			Provisioned: true,
			Capabilities: adapters.Capabilities{
				Endpoints: []adapters.Endpoint{adapters.EndpointChatCompletions, adapters.EndpointCompletions},
			},
			Workload: adapters.Workload{
				ID:            id,
				PublicModelID: id,
				Engine:        adapters.EngineRef{Name: "llama.cpp", Adapter: "llama-server", Backend: "cpu"},
				ModelSet: store.ModelSet{
					SetDigest: fmt.Sprintf("%064x", i+1),
					Format:    "gguf",
					Members: []store.FileMember{
						{Role: "model", RelativePath: fmt.Sprintf("model-%03d-00001-of-00002.gguf", i), Size: 4 << 30, SHA256: fmt.Sprintf("%064x", i+100)},
						{Role: "model", RelativePath: fmt.Sprintf("model-%03d-00002-of-00002.gguf", i), Size: 4 << 30, SHA256: fmt.Sprintf("%064x", i+200)},
					},
				},
			},
		}
	}
	return entries
}

type benchHandle struct {
	id       string
	workload adapters.Workload
	endpoint string
	waitCh   chan adapters.ExitResult
	stopOnce sync.Once
}

func (h *benchHandle) ID() string                       { return h.id }
func (h *benchHandle) Workload() adapters.Workload      { return h.workload }
func (h *benchHandle) ResidencyKey() string             { return h.workload.ResidencyKey() }
func (h *benchHandle) Endpoint() string                 { return h.endpoint }
func (h *benchHandle) PID() int                         { return 12345 }
func (h *benchHandle) State() adapters.InstanceState    { return adapters.StateReady }
func (h *benchHandle) Wait() <-chan adapters.ExitResult { return h.waitCh }
func (h *benchHandle) LogPath() string                  { return "" }
func (h *benchHandle) LogTail(int) string               { return "" }
func (h *benchHandle) Stop(context.Context) error {
	h.stopOnce.Do(func() {
		h.waitCh <- adapters.ExitResult{Intentional: true}
	})
	return nil
}

type benchLoader struct {
	startFn func(context.Context, adapters.Workload) (adapters.ProcessHandle, error)
}

func (l *benchLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	if l.startFn != nil {
		return l.startFn(ctx, w)
	}
	return &benchHandle{id: w.ID, workload: w, endpoint: "http://127.0.0.1:1", waitCh: make(chan adapters.ExitResult, 1)}, nil
}

func BenchmarkCatalogList(b *testing.B) {
	cat, err := NewCatalog(benchCatalogEntries(50)...)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		list := cat.List()
		if len(list) != 50 {
			b.Fatalf("got %d entries", len(list))
		}
	}
}

func BenchmarkCatalogGet(b *testing.B) {
	cat, err := NewCatalog(benchCatalogEntries(50)...)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, ok := cat.Get("org/model-025:q4_k_m"); !ok {
			b.Fatal("missing entry")
		}
	}
}

func BenchmarkStreamOutcomeObserve(b *testing.B) {
	chunk := []byte(
		"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"if err != nil { return error }\"}}]}\n\n" +
			"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello world token\"}}]}\n\n",
	)
	b.SetBytes(int64(len(chunk)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var s streamOutcome
		s.observe(chunk)
		if s.failed {
			b.Fatal("unexpected failure")
		}
	}
}

func BenchmarkSSEModelRewriter(b *testing.B) {
	var sb strings.Builder
	// Start with an already-prefixed event so unchanged -> changed buffer
	// reuse is exercised alongside steady-state rewriting.
	sb.WriteString("data: {\"id\":\"chatcmpl-0\",\"object\":\"chat.completion.chunk\",\"model\":\"worker-a/local-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"init \"}}]}\n\n")
	for i := 1; i < 50; i++ {
		fmt.Fprintf(&sb, "data: {\"id\":\"chatcmpl-%d\",\"object\":\"chat.completion.chunk\",\"model\":\"local-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token %d \"}}]}\n\n", i, i)
	}
	sb.WriteString("data: [DONE]\n\n")
	raw := []byte(sb.String())
	quoted := []byte(`"worker-a/local-model"`)

	// Verify correctness once before timing so corruption fails loudly.
	checkRW := newSSEModelRewriter(io.NopCloser(bytes.NewReader(raw)), quoted, "", defaultMaxPrefixedSSEEventBytes)
	verified, err := io.ReadAll(checkRW)
	_ = checkRW.Close()
	if err != nil {
		b.Fatalf("verify SSE rewrite: %v", err)
	}
	if bytes.Contains(verified, []byte(`"model":"local-model"`)) || bytes.Count(verified, quoted) != 50 {
		b.Fatalf("unexpected SSE rewrite output: count=%d", bytes.Count(verified, quoted))
	}

	scratch := make([]byte, 4096)
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		rw := newSSEModelRewriter(io.NopCloser(bytes.NewReader(raw)), quoted, "", defaultMaxPrefixedSSEEventBytes)
		for {
			_, err := rw.Read(scratch)
			if err == io.EOF {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
		}
		_ = rw.Close()
	}
}

func BenchmarkLocalState50Models(b *testing.B) {
	entries := benchCatalogEntries(50)
	cat, err := NewCatalog(entries...)
	if err != nil {
		b.Fatal(err)
	}
	loader := &benchLoader{}
	rt, err := NewRouter(Config{Host: "127.0.0.1"}, cat, loader)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() {
		if err := rt.Close(context.Background()); err != nil {
			b.Errorf("router close: %v", err)
		}
	})

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		st := rt.localState(cat.List())
		if len(st.Models) != 50 {
			b.Fatalf("got %d models", len(st.Models))
		}
	}
}

func BenchmarkUnreachableResident(b *testing.B) {
	slot := &residentSlot{key: "x", state: slotReady, handle: &benchHandle{}, unreachable: true}
	s := &scheduler{slots: map[string]*residentSlot{slot.key: slot}}
	target := proxyTarget{resident: &Lease{key: slot.key, s: s, handle: slot.handle}}
	b.ReportAllocs()
	for b.Loop() {
		if !target.checkDisconnect(b.Context(), "127.0.0.1:0", io.ErrUnexpectedEOF) {
			b.Fatal("expected listener loss")
		}
	}
}

func BenchmarkRealtimeFrameTracking(b *testing.B) {
	data := make([]byte, 4096)
	data[0], data[1], data[2], data[3] = 0x82, 126, 0x0f, 0xfc
	var stream realtimeReader
	b.ReportAllocs()
	b.SetBytes(int64(len(data)))
	for b.Loop() {
		stream.observe(data)
	}
	if stream.invalid || stream.closed || stream.remaining != 0 {
		b.Fatal("lost frame boundary")
	}
}

func BenchmarkProxyChat(b *testing.B) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"bench-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	defer upstream.Close()

	entry := CatalogEntry{
		PublicID:    "bench-model",
		Provisioned: true,
		Capabilities: adapters.Capabilities{
			Endpoints: []adapters.Endpoint{adapters.EndpointChatCompletions},
		},
		Workload: adapters.Workload{
			ID:            "bench-model",
			PublicModelID: "bench-model",
			Engine:        adapters.EngineRef{Name: "llama.cpp", Adapter: "llama-server", Backend: "cpu"},
			ModelSet:      store.ModelSet{SetDigest: strings.Repeat("a", 64), Format: "gguf"},
		},
	}
	cat, err := NewCatalog(entry)
	if err != nil {
		b.Fatal(err)
	}
	loader := &benchLoader{
		startFn: func(_ context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
			return &benchHandle{id: w.ID, workload: w, endpoint: upstream.URL, waitCh: make(chan adapters.ExitResult, 1)}, nil
		},
	}
	rt, err := NewRouter(Config{Host: "127.0.0.1"}, cat, loader)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() {
		if err := rt.Close(context.Background()); err != nil {
			b.Errorf("router close: %v", err)
		}
	})

	payload := []byte(`{"model":"bench-model","messages":[{"role":"user","content":"hi"}]}`)
	// Warm up cold load before measuring steady-state proxy performance.
	warmReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
	warmReq.Header.Set("Content-Type", "application/json")
	warmRec := httptest.NewRecorder()
	rt.Handler().ServeHTTP(warmRec, warmReq)
	if warmRec.Code != http.StatusOK {
		b.Fatalf("warmup status %d: %s", warmRec.Code, warmRec.Body.String())
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		rt.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			b.Fatalf("status %d", rec.Code)
		}
	}
}
