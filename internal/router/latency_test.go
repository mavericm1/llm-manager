package router

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func endpointTiming(t *testing.T, snap MetricsSnapshot, path string) EndpointMetrics {
	t.Helper()
	for _, ep := range snap.Endpoints {
		if ep.Path == path {
			return ep
		}
	}
	t.Fatalf("missing endpoint %q", path)
	return EndpointMetrics{}
}

func TestLatencyHistogramBoundsAndExposition(t *testing.T) {
	var h latencyHistogram
	if h.snapshot() != nil {
		t.Fatal("empty histogram should be omitted")
	}
	h.observe(time.Millisecond)
	h.observe(time.Millisecond + time.Nanosecond)
	h.observe(6 * time.Minute)
	s := h.snapshot()
	if s.Count != 3 || s.Buckets[0].Count != 1 || s.Buckets[1].Count != 2 || s.Buckets[len(s.Buckets)-1].Count != 2 ||
		s.SumSeconds != float64(6*time.Minute+2*time.Millisecond+time.Nanosecond)/1e9 {
		t.Fatalf("wrong cumulative histogram: %+v", s)
	}
	text := renderPrometheusMetrics(MetricsSnapshot{ColdLoad: s, Endpoints: []EndpointMetrics{{Path: "/v1/messages", FirstBody: s}}})
	for _, want := range []string{
		"# TYPE llmmgr_router_cold_load_seconds histogram",
		`llmmgr_router_cold_load_seconds_bucket{le="0.001"} 1`,
		`llmmgr_router_cold_load_seconds_bucket{le="+Inf"} 3`,
		"llmmgr_router_cold_load_seconds_count 3",
		`llmmgr_router_endpoint_first_body_seconds_bucket{endpoint="/v1/messages",le="+Inf"} 3`,
		`llmmgr_router_endpoint_first_body_seconds_count{endpoint="/v1/messages"} 3`,
		`llmmgr_router_endpoint_first_body_seconds_sum{endpoint="/v1/messages"} 360.002000001`,
	} {
		if !strings.Contains(text, "\n"+want+"\n") {
			t.Errorf("missing sample %q", want)
		}
	}
}

func TestLatencyIgnoresErrorStreams(t *testing.T) {
	for _, code := range []int{http.StatusTemporaryRedirect, http.StatusBadRequest, http.StatusBadGateway} {
		m := &routeMetrics{}
		rec := &statusRecorder{ResponseWriter: httptest.NewRecorder(), metrics: m, started: time.Now()}
		rec.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		rec.WriteHeader(code)
		_, _ = rec.Write([]byte("data: error\n\n"))
		if rec.status != code || !rec.streamStarted.IsZero() || m.streams.Load() != 0 || m.firstBody.snapshot() != nil {
			t.Errorf("status %d was counted as a successful stream or body write", code)
		}
	}
}

func TestLatencyInvalidDurationAndEmptySeries(t *testing.T) {
	var h latencyHistogram
	h.observe(-time.Nanosecond)
	if s := h.snapshot(); s == nil || s.Count != 1 || s.SumSeconds != 0 || s.Buckets[0].Count != 1 {
		t.Fatalf("negative sample corrupted the histogram: %+v", s)
	}
	if strings.Contains(renderPrometheusMetrics(MetricsSnapshot{ColdLoad: &LatencyHistogram{}}), "cold_load_seconds_count ") {
		t.Fatal("rendered an empty series")
	}
}

func TestLatencyHistogramConcurrent(t *testing.T) {
	var h latencyHistogram
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 1000 {
				h.observe(time.Second)
			}
		})
	}
	for range 100 {
		s := h.snapshot()
		if s == nil {
			continue
		}
		if s.SumSeconds != float64(s.Count) {
			t.Fatalf("sum and count disagree: %+v", s)
		}
		var previous uint64
		for _, b := range s.Buckets {
			if b.Count < previous || b.Count > s.Count {
				t.Fatalf("inconsistent live counts: %+v", s)
			}
			previous = b.Count
		}
	}
	wg.Wait()
	if s := h.snapshot(); s.Count != 8000 || s.SumSeconds != 8000 {
		t.Fatalf("lost observations: %+v", s)
	}
}

func TestLatencyFirstBodyUsesFirstNonemptyWrite(t *testing.T) {
	m := &routeMetrics{}
	rec := &statusRecorder{ResponseWriter: httptest.NewRecorder(), metrics: m, started: time.Now()}
	rec.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	rec.WriteHeader(http.StatusOK)
	rec.Flush()
	_, _ = rec.Write(nil)
	if m.firstBody.snapshot() != nil {
		t.Fatal("header, flush or empty write counted as first body")
	}
	_, _ = rec.Write([]byte(": heartbeat\n\n"))
	first := m.firstBody.snapshot()
	_, _ = rec.Write([]byte("data: next\n\n"))
	if got := m.firstBody.snapshot(); got == nil || got.Count != 1 || got.SumSeconds != first.SumSeconds || m.streams.Load() != 1 {
		t.Fatalf("first write changed: %+v", got)
	}
}

func TestLatencyMetricsJSON(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	const id = "private-model-id"
	const path = "/v1/chat/completions"
	entry := CatalogEntry{PublicID: id, Workload: newTestWorkload(t, id, id), Provisioned: true, Capabilities: fake.DefaultCapabilities()}
	rt, srv := testRouter(t, Config{}, loader, entry)
	for _, model := range []string{"missing", id, id} {
		resp := postJSON(t, srv, path, chatBody(model, false))
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}
	waitMetrics(t, rt, "completed requests", func(s MetricsSnapshot) bool { return s.RequestsSucceeded+s.RequestsFailed == 3 })
	resp, err := srv.Client().Get(srv.URL + "/metrics?format=json")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil || strings.Contains(string(body), id) {
		t.Fatalf("metrics read failed or leaked model ID: %v", err)
	}
	var snap MetricsSnapshot
	if err := json.Unmarshal(body, &snap); err != nil {
		t.Fatal(err)
	}
	ep := endpointTiming(t, snap, path)
	if snap.ColdLoad == nil || snap.ColdLoad.Count != 1 || ep.Admission == nil || ep.Admission.Count != 2 ||
		ep.FirstBody == nil || ep.FirstBody.Count != 2 || ep.Stream != nil || ep.Errors != 1 {
		t.Fatalf("unexpected samples: %+v, loads %+v", ep, snap.ColdLoad)
	}
}

func TestMetricsSSEErrorAfterSuccessHeader(t *testing.T) {
	t.Run("after heartbeat", func(t *testing.T) {
		testMetricsSSEError(t, ": heartbeat\r\n\r\ndata: {\"choices\":[]}\n\n")
	})
	t.Run("split byte order mark", func(t *testing.T) {
		testMetricsSSEError(t, "\xef", "\xbb", "\xbf")
	})
}

func testMetricsSSEError(t *testing.T, prefix ...string) {
	const path = "/v1/chat/completions"
	const failure = "data: {\"error\":{\"code\":503,\"message\":\"server is shutting down\",\"type\":\"unavailable_error\"}}\n\n"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		for _, chunk := range prefix {
			_, _ = io.WriteString(w, chunk)
			w.(http.Flusher).Flush()
		}
		_, _ = io.WriteString(w, failure)
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, srv := testRouter(t, Config{}, nativeLoader{loader, upstream.URL}, nativeEntry(t, "x", AllNativeAPIs))
	code, body := nativePost(t, srv, path, `{"model":"x","stream":true,"messages":[]}`, nil)
	if code != 200 || body != strings.Join(prefix, "")+failure {
		t.Fatalf("stream changed: %d %q", code, body)
	}
	snap := waitMetrics(t, rt, "finished stream", func(s MetricsSnapshot) bool { return s.RequestsSucceeded+s.RequestsFailed == 1 })
	ep := endpointTiming(t, snap, path)
	if snap.RequestsFailed != 1 || ep.Errors != 1 || ep.Canceled != 0 || ep.Streams != 1 || ep.Stream == nil || ep.Stream.Count != 1 {
		t.Fatalf("succeeded %d failed %d endpoint %+v", snap.RequestsSucceeded, snap.RequestsFailed, ep)
	}
}

func TestStreamOutcomeBoundaries(t *testing.T) {
	large := strings.Repeat("x", maxOutcomeEvent*2)
	for _, tc := range []struct {
		name, body string
		failed     bool
	}{
		{"initial BOM", "\ufeffdata: {\"error\":{}}\n\n", true},
		{"initial BOM before event", "\ufeffevent: error\r\ndata: {}\r\n\r\n", true},
		{"later BOM", ": ping\n\n\ufeffdata: {\"error\":{}}\n\n", false},
		{"double BOM", "\ufeff\ufeffdata: {\"error\":{}}\n\n", false},
		{"delta", "data: {\"choices\":[{\"delta\":{\"error\":true,\"content\":\"response.failed\"}}],\"error\":null}\n\ndata: [DONE]\n\n", false},
		{"heartbeat", ": event: error\n\nevent: error\n\ndata: {}\n\n", false},
		{"multiline", "data: {\r\ndata:  \"error\":{}\r\ndata: }\r\n\r\n", true},
		{"response", "data: {\"type\":\"response.failed\"}\n\n", true},
		{"escaped", "data: {\"err\\u006fr\":{\"code\":503}}\n\n", true},
		{"native", "event: error\rdata: {}\r\r", true},
		{"malformed", "data: {\"error\":\n\n", false},
		{"large", "data: " + large + "\n\ndata: [DONE]\n\n", false},
		{"recover", "data: " + large + "\n\ndata: {\"error\":{}}\n\n", true},
		{"named large", "event: error\ndata: " + large + "\n\n", true},
		{"large event override", "event: error\nevent: " + large + "\ndata: {}\n\n", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var s streamOutcome
			b := []byte(tc.body)
			for i := range b {
				s.observe(b[i : i+1])
			}
			if s.failed != tc.failed || len(s.line) > maxOutcomeEvent || len(s.data) > maxOutcomeEvent {
				t.Fatalf("failure=%t, line=%d data=%d", s.failed, len(s.line), len(s.data))
			}
		})
	}
}
