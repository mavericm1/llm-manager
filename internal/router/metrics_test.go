package router

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

// ---------------------------------------------------------------------------
// GET /metrics — exposition format, JSON mode, bearer auth.
// ---------------------------------------------------------------------------

// waitMetrics polls rt.MetricsSnapshot until pred is satisfied or a bounded
// deadline (2s) expires, returning the first satisfying snapshot.
//
// Why this exists: net/http flushes the complete response body to the client
// BEFORE the handler goroutine runs its deferred telemetry increments
// (e.g. requestsSucceeded/requestsFailed in makeInferenceHandler). Reading
// rt.MetricsSnapshot() immediately after io.ReadAll(resp.Body) therefore
// races with those defers. Every HTTP-driven test that inspects deferred
// counters must wait for them with this helper instead of sleeping.
func waitMetrics(t *testing.T, rt *Router, desc string, pred func(MetricsSnapshot) bool) MetricsSnapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		snap := rt.MetricsSnapshot()
		if pred(snap) {
			return snap
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out after 2s waiting for %s; last snapshot: %+v", desc, snap)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestMetricsPrometheusExpositionFormat(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	prov := CatalogEntry{
		PublicID:     "metrics-prov",
		Workload:     newTestWorkload(t, "metrics-prov", "metrics-prov"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	missing := CatalogEntry{
		PublicID:    "metrics-missing",
		Workload:    newTestWorkload(t, "metrics-missing", "metrics-missing"),
		Provisioned: false,
	}
	_, srv := testRouter(t, Config{}, loader, prov, missing)

	resp, err := srv.Client().Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics = %d, want 200: %s", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/plain; version=0.0.4; charset=utf-8" {
		t.Errorf("Content-Type = %q, want the Prometheus exposition text type", ct)
	}
	text := string(body)

	// Every documented metric carries its # HELP and # TYPE headers.
	scalars := []struct {
		name string
		typ  string
	}{
		{"llmmgr_router_requests_total", "counter"},
		{"llmmgr_router_requests_succeeded_total", "counter"},
		{"llmmgr_router_requests_failed_total", "counter"},
		{"llmmgr_router_cold_loads_total", "counter"},
		{"llmmgr_router_load_failures_total", "counter"},
		{"llmmgr_router_evictions_total", "counter"},
		{"llmmgr_router_queue_rejects_total", "counter"},
		{"llmmgr_router_catalog_reloads_total", "counter"},
		{"llmmgr_router_catalog_reload_failures_total", "counter"},
		{"llmmgr_router_max_loaded", "gauge"},
		{"llmmgr_router_active_residents", "gauge"},
		{"llmmgr_router_loading_slots", "gauge"},
		{"llmmgr_router_stopping_slots", "gauge"},
		{"llmmgr_router_in_flight_requests", "gauge"},
		{"llmmgr_router_queued_waiters", "gauge"},
		{"llmmgr_router_catalog_models", "gauge"},
		{"llmmgr_router_catalog_models_provisioned", "gauge"},
	}
	deviceMetrics := []string{
		"llmmgr_router_device_total_bytes",
		"llmmgr_router_device_usable_bytes",
		"llmmgr_router_device_reserved_bytes",
	}
	for _, m := range scalars {
		if !strings.Contains(text, "# HELP "+m.name+" ") {
			t.Errorf("missing # HELP header for %s", m.name)
		}
		if !strings.Contains(text, "# TYPE "+m.name+" "+m.typ+"\n") {
			t.Errorf("missing # TYPE %s header for %s", m.typ, m.name)
		}
		if !strings.Contains(text, "\n"+m.name+" ") {
			t.Errorf("missing sample line for %s", m.name)
		}
	}
	// Device gauges: headers always; sample lines only with a ledger (none
	// here, so only the headers are asserted).
	for _, name := range deviceMetrics {
		if !strings.Contains(text, "# HELP "+name+" ") {
			t.Errorf("missing # HELP header for %s", name)
		}
		if !strings.Contains(text, "# TYPE "+name+" gauge\n") {
			t.Errorf("missing # TYPE gauge header for %s", name)
		}
	}

	// Catalog gauges reflect the configured entries.
	if !strings.Contains(text, "\nllmmgr_router_catalog_models 2\n") {
		t.Errorf("catalog_models gauge wrong:\n%s", text)
	}
	if !strings.Contains(text, "\nllmmgr_router_catalog_models_provisioned 1\n") {
		t.Errorf("catalog_models_provisioned gauge wrong:\n%s", text)
	}
	if !strings.Contains(text, "\nllmmgr_router_max_loaded 1\n") {
		t.Errorf("max_loaded gauge wrong:\n%s", text)
	}

	// Every non-comment line is a valid metric sample line:
	// name[{labels}] value.
	for _, line := range strings.Split(strings.TrimSpace(text), "\n") {
		if strings.HasPrefix(line, "#") || line == "" {
			continue
		}
		nameEnd := strings.IndexAny(line, " {")
		if nameEnd <= 0 {
			t.Errorf("invalid metric line %q", line)
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			t.Errorf("invalid metric line %q (want name + value)", line)
		}
	}

	// ZERO path/credential leakage: the exposition never carries filesystem
	// paths or engine paths.
	for _, leak := range []string{"/models/", "/usr/bin", "fake-engine", "BaseDir", "base_dir", "abs_path", "AbsPath"} {
		if strings.Contains(text, leak) {
			t.Errorf("/metrics leaks marker %q:\n%s", leak, text)
		}
	}
}

func TestMetricsJSONFormat(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "json-metrics",
		Workload:     newTestWorkload(t, "json-metrics", "json-metrics"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	// ?format=json selects the JSON encoding.
	resp, err := srv.Client().Get(srv.URL + "/metrics?format=json")
	if err != nil {
		t.Fatalf("GET /metrics?format=json: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	var snap MetricsSnapshot
	if err := json.Unmarshal(body, &snap); err != nil {
		t.Fatalf("decode JSON metrics %q: %v", body, err)
	}
	if snap.CatalogModelsTotal != 1 || snap.CatalogModelsProvisioned != 1 {
		t.Errorf("catalog gauges = %+v, want 1/1", snap)
	}
	if snap.MaxLoaded != 1 {
		t.Errorf("MaxLoaded = %d, want 1", snap.MaxLoaded)
	}
	if len(snap.Devices) != 0 {
		t.Errorf("Devices = %+v, want empty without a ledger", snap.Devices)
	}

	// Accept: application/json also selects JSON.
	req, err := http.NewRequest(http.MethodGet, srv.URL+"/metrics", nil)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Accept", "application/json")
	resp2, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("GET /metrics (Accept json): %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if ct := resp2.Header.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Accept-json Content-Type = %q, want application/json", ct)
	}
	var snap2 MetricsSnapshot
	if err := json.Unmarshal(body2, &snap2); err != nil {
		t.Fatalf("decode JSON metrics %q: %v", body2, err)
	}

	// Default (no query, no Accept json) stays the text exposition.
	resp3, err := srv.Client().Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	body3, _ := io.ReadAll(resp3.Body)
	_ = resp3.Body.Close()
	if ct := resp3.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Errorf("default Content-Type = %q, want text/plain exposition", ct)
	}
	if !strings.Contains(string(body3), "# TYPE llmmgr_router_requests_total counter") {
		t.Errorf("default body is not the Prometheus exposition:\n%s", body3)
	}
}

func TestMetricsBearerAuthEnforced(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{APIKey: "secret-metrics-key"}, loader)

	// No Authorization header → 401.
	resp, err := srv.Client().Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("GET /metrics without key = %d, want 401: %s", resp.StatusCode, body)
	}

	// Wrong key → 401.
	req, err := http.NewRequest(http.MethodGet, srv.URL+"/metrics", nil)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer wrong-key")
	resp2, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("GET /metrics wrong key: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusUnauthorized {
		t.Fatalf("GET /metrics wrong key = %d, want 401: %s", resp2.StatusCode, body2)
	}

	// Correct key → 200, and the key itself never appears in the response.
	req3, err := http.NewRequest(http.MethodGet, srv.URL+"/metrics", nil)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req3.Header.Set("Authorization", "Bearer secret-metrics-key")
	resp3, err := srv.Client().Do(req3)
	if err != nil {
		t.Fatalf("GET /metrics with key: %v", err)
	}
	body3, _ := io.ReadAll(resp3.Body)
	_ = resp3.Body.Close()
	if resp3.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics with key = %d, want 200: %s", resp3.StatusCode, body3)
	}
	if strings.Contains(string(body3), "secret-metrics-key") {
		t.Error("/metrics response leaks the API key")
	}
}

func TestStatusRecorderImplicitOK(t *testing.T) {
	t.Parallel()
	rec := &statusRecorder{ResponseWriter: httptest.NewRecorder()}
	if _, err := rec.Write([]byte("ok")); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if rec.status != http.StatusOK {
		t.Errorf("status after implicit Write = %d, want 200", rec.status)
	}
}

// A client may close its TCP connection as soon as it has Content-Length
// bytes. Make the request context reflect that before the proxy returns.
type closeAfterReply struct {
	*httptest.ResponseRecorder
	length int
	cancel context.CancelFunc
}

func (w *closeAfterReply) Write(p []byte) (int, error) {
	n, err := w.ResponseRecorder.Write(p)
	if w.Body.Len() == w.length {
		w.cancel()
	}
	return n, err
}

func TestClientCloseAfterFixedLengthReply(t *testing.T) {
	const body = `{"model":"a","reply":"ok"}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(upstream.Close)
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, masterConfig(), nativeLoader{loader, upstream.URL}, nativeEntry(t, "a", 0))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	req := httptest.NewRequestWithContext(ctx, "POST", "/v1/chat/completions", strings.NewReader(chatBody("a", false)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Session-ID", "one")
	w := &closeAfterReply{httptest.NewRecorder(), len(body), cancel}
	rt.Handler().ServeHTTP(w, req)
	if ctx.Err() == nil || w.Code != 200 || w.Body.String() != body {
		t.Fatalf("expected close after full reply, got %d %q, context error %v", w.Code, w.Body, ctx.Err())
	}
	snap := rt.MetricsSnapshot()
	ep := endpointTiming(t, snap, req.URL.Path)
	if snap.RequestsSucceeded != 1 || snap.RequestsFailed != 0 || ep.Canceled != 0 || ep.Errors != 0 {
		t.Errorf("late close counted as a failure: succeeded %d failed %d canceled %d errors %d",
			snap.RequestsSucceeded, snap.RequestsFailed, ep.Canceled, ep.Errors)
	}
	rt.cluster.mu.Lock()
	defer rt.cluster.mu.Unlock()
	if b := rt.cluster.affinity.lookup(explicitHint("a", "one"), time.Now()); b == nil || b.outcome != affinitySuccess {
		t.Error("late close lost the session binding")
	}
}

func TestClientCloseRequiresCompleteReply(t *testing.T) {
	for _, tc := range []struct {
		name, length                         string
		stream, early, aborted, wantCanceled bool
	}{
		{name: "two writes", length: "4"},
		{name: "before last write", length: "4", early: true, wantCanceled: true},
		{name: "truncated", length: "5", wantCanceled: true},
		{name: "unknown length", wantCanceled: true},
		{name: "aborted proxy", length: "4", aborted: true, wantCanceled: true},
		{name: "event stream", length: "4", stream: true, wantCanceled: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			rec := &statusRecorder{ResponseWriter: httptest.NewRecorder(), ctx: ctx, metrics: &routeMetrics{}}
			if tc.length != "" {
				rec.Header().Set("Content-Length", tc.length)
			}
			if tc.stream {
				rec.Header().Set("Content-Type", "text/event-stream")
			}
			_, _ = rec.Write([]byte("ab"))
			if tc.early {
				cancel()
			}
			_, _ = rec.Write([]byte("cd"))
			cancel()
			if got := rec.clientCanceled(!tc.aborted); got != tc.wantCanceled {
				t.Fatalf("clientCanceled = %t, want %t", got, tc.wantCanceled)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Counter increments: cold loads, requests, load failures, evictions, queue
// rejects.
// ---------------------------------------------------------------------------

func TestMetricsRequestAndColdLoadCounters(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "deterministic reply"},
	})
	entry := CatalogEntry{
		PublicID:     "counter-model",
		Workload:     newTestWorkload(t, "counter-model", "counter-model"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	rt, srv := testRouter(t, Config{}, loader, entry)

	// Unknown model: counted as a request AND a failure (404), no load.
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("nope", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown model = %d, want 404: %s", resp.StatusCode, body)
	}

	// Successful cold-load request.
	resp2 := postJSON(t, srv, "/v1/chat/completions", chatBody("counter-model", false))
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("chat = %d, want 200: %s", resp2.StatusCode, body2)
	}

	// The deferred succeeded/failed increments run after the response body
	// reaches the client; wait for them before asserting.
	snap := waitMetrics(t, rt, "2 inference requests counted", func(s MetricsSnapshot) bool {
		return s.RequestsTotal == 2 && s.RequestsSucceeded == 1 &&
			s.RequestsFailed == 1 && s.InFlightRequests == 0
	})
	if snap.ColdLoadsTotal != 1 {
		t.Errorf("ColdLoadsTotal = %d, want 1", snap.ColdLoadsTotal)
	}
	if snap.LoadFailuresTotal != 0 {
		t.Errorf("LoadFailuresTotal = %d, want 0", snap.LoadFailuresTotal)
	}
	if snap.ActiveResidents != 1 {
		t.Errorf("ActiveResidents = %d, want 1", snap.ActiveResidents)
	}
	if snap.InFlightRequests != 0 {
		t.Errorf("InFlightRequests = %d, want 0 after completion", snap.InFlightRequests)
	}
	// /metrics scrapes themselves are never counted as inference requests.
	scrapeResp, err := srv.Client().Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	_ = scrapeResp.Body.Close()
	if got := rt.MetricsSnapshot().RequestsTotal; got != 2 {
		t.Errorf("RequestsTotal = %d after a /metrics scrape, want 2", got)
	}
}

func TestMetricsLoadFailureCounter(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		StartErr: errors.New("injected spawn failure"),
	})
	entry := CatalogEntry{
		PublicID:     "failing-model",
		Workload:     newTestWorkload(t, "failing-model", "failing-model"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	rt, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("failing-model", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("failing load = %d, want 503: %s", resp.StatusCode, body)
	}

	snap := waitMetrics(t, rt, "failed request counters settled", func(s MetricsSnapshot) bool {
		return s.RequestsFailed == 1 && s.RequestsSucceeded == 0 &&
			s.LoadFailuresTotal == 1 && s.InFlightRequests == 0
	})
	if snap.RequestsTotal != 1 {
		t.Errorf("RequestsTotal = %d, want 1", snap.RequestsTotal)
	}
	if snap.ColdLoadsTotal != 1 {
		t.Errorf("ColdLoadsTotal = %d, want 1 (the attempted load)", snap.ColdLoadsTotal)
	}
	ep := endpointTiming(t, snap, "/v1/chat/completions")
	if snap.ColdLoad != nil || snap.FailedLoad == nil || snap.FailedLoad.Count != 1 || ep.Admission != nil || ep.FirstBody != nil {
		t.Fatalf("wrong startup outcome: %+v, ready %+v, failed %+v", ep, snap.ColdLoad, snap.FailedLoad)
	}
	if !strings.Contains(renderPrometheusMetrics(snap), "\nllmmgr_router_failed_load_seconds_count 1\n") {
		t.Fatal("failed startup duration missing from scrape")
	}
	if snap.ActiveResidents != 0 {
		t.Errorf("ActiveResidents = %d, want 0 after a failed load", snap.ActiveResidents)
	}
}

func TestMetricsQueueRejectCounter(t *testing.T) {
	t.Parallel()
	gate, _ := newGateLoader(t)
	entry := CatalogEntry{
		PublicID:     "reject-model",
		Workload:     newTestWorkload(t, "reject-model", "reject-model"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	rt, srv := testRouter(t, Config{MaxQueueDepth: 1, LoadTimeout: 30 * time.Second}, gate, entry)

	// Request 1 holds the (gated) load; the queue now holds its waiter.
	done := make(chan int, 1)
	go func() {
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody("reject-model", false))
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("request 1 = %d, want 200: %s", resp.StatusCode, body)
		}
		done <- resp.StatusCode
	}()
	gate.waitStarted(t)

	// Request 2 hits the full queue → 429 + counter.
	resp2 := postJSON(t, srv, "/v1/chat/completions", chatBody("reject-model", false))
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("request 2 = %d, want 429: %s", resp2.StatusCode, body2)
	}
	// The 429 handler's deferred telemetry runs after the body reaches the
	// client; wait for the reject counter to settle.
	snap := waitMetrics(t, rt, "queue rejection counted", func(s MetricsSnapshot) bool {
		return s.QueueRejectsTotal == 1
	})
	if snap.QueuedWaiters != 1 {
		t.Errorf("QueuedWaiters = %d, want 1 while the gate is closed", snap.QueuedWaiters)
	}

	gate.open()
	<-done
}

func TestMetricsEvictionCounter(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "eviction test reply"},
	})
	entryA := CatalogEntry{
		PublicID:     "evict-a",
		Workload:     newTestWorkload(t, "evict-a", "evict-a"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	entryB := CatalogEntry{
		PublicID:     "evict-b",
		Workload:     newTestWorkload(t, "evict-b", "evict-b"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	// MinResidency is tiny so A becomes an eviction victim immediately
	// after its single request completes.
	rt, srv := testRouter(t, Config{MaxLoaded: 1, MinResidency: 20 * time.Millisecond}, loader, entryA, entryB)

	respA := postJSON(t, srv, "/v1/chat/completions", chatBody("evict-a", false))
	bodyA, _ := io.ReadAll(respA.Body)
	_ = respA.Body.Close()
	if respA.StatusCode != http.StatusOK {
		t.Fatalf("request A = %d, want 200: %s", respA.StatusCode, bodyA)
	}
	// Let A cross MinResidency and go idle.
	time.Sleep(80 * time.Millisecond)

	// Request B forces the LRU eviction of idle A.
	respB := postJSON(t, srv, "/v1/chat/completions", chatBody("evict-b", false))
	bodyB, _ := io.ReadAll(respB.Body)
	_ = respB.Body.Close()
	if respB.StatusCode != http.StatusOK {
		t.Fatalf("request B = %d, want 200: %s", respB.StatusCode, bodyB)
	}

	// The deferred succeeded/failed increments for A and B run after their
	// response bodies reach the client; wait for them to settle.
	snap := waitMetrics(t, rt, "eviction and request counters settled", func(s MetricsSnapshot) bool {
		return s.EvictionsTotal == 1 && s.RequestsSucceeded == 2 && s.InFlightRequests == 0
	})
	if snap.ColdLoadsTotal != 2 {
		t.Errorf("ColdLoadsTotal = %d, want 2 (A then B)", snap.ColdLoadsTotal)
	}
	if snap.ActiveResidents != 1 {
		t.Errorf("ActiveResidents = %d, want 1 (B resident)", snap.ActiveResidents)
	}
}

// ---------------------------------------------------------------------------
// Per-device ResourceLedger gauges.
// ---------------------------------------------------------------------------

func TestMetricsDeviceLedgerGauges(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	ledger, err := NewResourceLedger([]DeviceCapacity{
		{ID: HostRAMDeviceID, Kind: DeviceKindRAM, Index: 0, Name: "System RAM",
			TotalBytes: 64 << 30, UsableBytes: 60 << 30},
		{ID: GPUDeviceID(DeviceKindCUDA, 0), Kind: DeviceKindCUDA, Index: 0, Name: "Test GPU",
			TotalBytes: 24 << 30, UsableBytes: 22 << 30},
	})
	if err != nil {
		t.Fatalf("NewResourceLedger: %v", err)
	}
	rt, srv := testRouter(t, Config{MaxLoaded: 2, Ledger: ledger}, loader)

	// Text exposition: labeled per-device gauges for both devices.
	resp, err := srv.Client().Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	text := string(body)
	for _, want := range []string{
		"llmmgr_router_device_total_bytes{device=\"host-ram\",kind=\"ram\"} " + itoa(64<<30),
		"llmmgr_router_device_usable_bytes{device=\"host-ram\",kind=\"ram\"} " + itoa(60<<30),
		"llmmgr_router_device_reserved_bytes{device=\"host-ram\",kind=\"ram\"} 0",
		"llmmgr_router_device_total_bytes{device=\"cuda:0\",kind=\"cuda\"} " + itoa(24<<30),
		"llmmgr_router_device_usable_bytes{device=\"cuda:0\",kind=\"cuda\"} " + itoa(22<<30),
		"llmmgr_router_device_reserved_bytes{device=\"cuda:0\",kind=\"cuda\"} 0",
	} {
		if !strings.Contains(text, "\n"+want+"\n") {
			t.Errorf("missing device gauge line %q:\n%s", want, text)
		}
	}

	// A live reservation shows up in the reserved gauge.
	if _, err := ledger.TryReserve("gauge-test", []Allocation{{Device: "cuda:0", Bytes: 1 << 30}}); err != nil {
		t.Fatalf("TryReserve: %v", err)
	}
	snap := rt.MetricsSnapshot()
	if len(snap.Devices) != 2 {
		t.Fatalf("Devices = %+v, want 2 entries", snap.Devices)
	}
	var cuda DeviceMetrics
	for _, d := range snap.Devices {
		if d.Device == "cuda:0" {
			cuda = d
		}
	}
	if cuda.ReservedBytes != 1<<30 {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d", cuda.ReservedBytes, 1<<30)
	}
	if cuda.TotalBytes != 24<<30 || cuda.UsableBytes != 22<<30 {
		t.Errorf("cuda:0 capacity = %+v, want 24/22 GiB", cuda)
	}
}

// itoa formats a uint64 for the gauge-line assertions.
func itoa(v uint64) string {
	return strconv.FormatUint(v, 10)
}
