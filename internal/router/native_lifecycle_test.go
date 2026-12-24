package router

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

func TestNativeStreams(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ path, first, rest string }{
		{"/v1/responses", "event: response.created\r\ndata: {}\r\n\r\n", "event: response.function_call_arguments.delta\ndata: {\"delta\":\"{}\"}\n\nevent: response.failed\ndata: {}\n\n"},
		{"/v1/messages", "event: message_start\ndata: {}\n\n", "event: ping\ndata: {}\n\nevent: content_block_delta\ndata: {\"type\":\"input_json_delta\"}\n\nevent: error\ndata: {}\n\n"},
	} {
		for _, mode := range []string{"finish", "cancel", "truncate"} {
			t.Run(tc.path+"/"+mode, func(t *testing.T) {
				var calls atomic.Int32
				resume := make(chan struct{})
				release := sync.OnceFunc(func() { close(resume) })
				canceled := make(chan struct{}, 1)
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
					_, _ = io.WriteString(w, tc.first)
					w.(http.Flusher).Flush()
					select {
					case <-r.Context().Done():
						canceled <- struct{}{}
						return
					case <-resume:
					}
					if mode == "truncate" {
						panic(http.ErrAbortHandler)
					}
					_, _ = io.WriteString(w, tc.rest)
				}))
				t.Cleanup(upstream.Close)
				loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
				other := nativeEntry(t, "other", native.Messages)
				rt, srv := testRouter(t, Config{MinResidency: time.Millisecond, IdleTTL: 50 * time.Millisecond}, nativeLoader{loader, upstream.URL}, nativeEntry(t, "x", native.All), other)
				defer release()
				client := &http.Client{Timeout: 4 * time.Second}
				resp, err := client.Post(srv.URL+tc.path, "application/json", strings.NewReader(`{"model":"x","stream":true}`))
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = resp.Body.Close() }()
				buf := make([]byte, len(tc.first))
				if _, err := io.ReadFull(resp.Body, buf); err != nil || string(buf) != tc.first {
					t.Fatalf("first frame %q: %v", buf, err)
				}
				if err := rt.ReloadCatalog(other); err != nil {
					t.Fatal(err)
				}
				if status, _ := nativePost(t, srv, "/v1/messages/count_tokens", `{"model":"other"}`, nil); status != 400 {
					t.Fatalf("unsupported count status %d", status)
				}
				time.Sleep(75 * time.Millisecond) // cross the idle TTL with a live stream
				if snap := rt.MetricsSnapshot(); snap.InFlightRequests != 1 || snap.EvictionsTotal != 0 || rt.limiter.Reserved() != 0 {
					t.Fatalf("stream not protected or budget retained: %+v", snap)
				}
				if mode == "cancel" {
					_ = resp.Body.Close()
					select {
					case <-canceled:
					case <-time.After(2 * time.Second):
						t.Fatal("disconnect did not cancel upstream")
					}
				} else {
					release()
					b, err := io.ReadAll(resp.Body)
					if mode == "finish" && (err != nil || string(b) != tc.rest) {
						t.Fatalf("remaining stream %q: %v", b, err)
					}
					if mode == "truncate" && (err == nil || len(b) != 0) {
						t.Fatalf("truncated stream %q: %v", b, err)
					}
				}
				snap := waitMetrics(t, rt, "release and idle eviction", func(s MetricsSnapshot) bool {
					return s.InFlightRequests == 0 && s.ActiveResidents == 0 && s.EvictionsTotal == 1
				})
				if calls.Load() != 1 || loader.startCount() != 1 {
					t.Fatal("replayed request or unnecessary load")
				}
				for _, m := range snap.Endpoints {
					if m.Path == tc.path && (m.Streams != 1 || m.Active != 0 || m.Requests != 1 || m.DurationSeconds <= 0 || (m.Canceled == 1) != (mode == "cancel") || (m.Errors == 1) != (mode != "finish")) {
						t.Fatalf("stream metrics %+v", m)
					}
				}
				if !strings.Contains(renderPrometheusMetrics(snap), `llmmgr_router_endpoint_streams_total{endpoint="`+tc.path+`"} 1`) {
					t.Fatal("missing stream counter")
				}
			})
		}
	}
}

func TestNativeSharedColdLoad(t *testing.T) {
	t.Parallel()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, "{}") }))
	t.Cleanup(upstream.Close)
	gate, _ := newGateLoader(t)
	open := sync.OnceFunc(gate.open)
	rt, srv := testRouter(t, Config{MaxQueueDepth: 4}, nativeLoader{gate, upstream.URL}, nativeEntry(t, "x", native.All))
	defer open()
	results := make(chan int, 4)
	for _, path := range []string{"/v1/messages", "/v1/responses", "/v1/chat/completions", "/v1/messages/count_tokens"} {
		go func() {
			resp, err := srv.Client().Post(srv.URL+path, "application/json", strings.NewReader(`{"model":"x"}`))
			if err != nil {
				results <- 0
				return
			}
			_ = resp.Body.Close()
			results <- resp.StatusCode
		}()
	}
	waitMetrics(t, rt, "mixed-protocol queue", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 4 })
	status, body := nativePost(t, srv, "/v1/messages", `{"model":"x"}`, nil)
	if status != 429 {
		t.Fatalf("queue status %d", status)
	}
	checkNativeError(t, body, true, "rate_limit_error")
	open()
	for range 4 {
		if got := <-results; got != 200 {
			t.Fatalf("status %d", got)
		}
	}
	if gate.startCount() != 1 {
		t.Fatal("mixed protocols did not coalesce")
	}
	if err := rt.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
}

func TestNativeAdmissionErrors(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name   string
		status int
		kind   string
	}{
		{"startup", 503, "overloaded_error"}, {"timeout", 504, "api_error"}, {"capacity", 503, "overloaded_error"}, {"proxy", 502, "api_error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{}
			entry := nativeEntry(t, "x", native.All)
			var opt fake.LoaderConfig
			switch tc.name {
			case "startup":
				opt.StartErr = errors.New("private /path/to/binary")
			case "timeout":
				cfg.LoadTimeout = 50 * time.Millisecond
				opt.StartDelay = time.Second
			case "capacity":
				cfg.Ledger = mustNewLedger(t, testGPU(0, 24*testGib), testHostRAM(64*testGib))
				entry.Workload = ledgerWorkload(t, "x", "cuda", 40*testGib)
				entry.Workload.Engine.Name = "llama.cpp"
				entry.Workload.Engine.Version = "b13449-r1"
				entry.Adapter = llama.NewAdapter(nil)
			}
			l, _ := newRecordingLoader(t, opt)
			_, srv := testRouter(t, cfg, nativeLoader{l, "http://127.0.0.1:0"}, entry)
			status, body := nativePost(t, srv, "/v1/messages", `{"model":"x"}`, nil)
			if status != tc.status || strings.Contains(body, "127.0.0.1") || strings.Contains(body, "/path/") {
				t.Fatalf("status %d: %s", status, body)
			}
			checkNativeError(t, body, true, tc.kind)
			if cfg.Ledger != nil {
				assertLedgerClean(t, cfg.Ledger)
				if l.startCount() != 0 {
					t.Fatal("started impossible workload")
				}
			}
		})
	}
}
