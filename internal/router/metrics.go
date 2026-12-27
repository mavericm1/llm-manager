// Router telemetry (ARCHITECTURE.md §9: "Add /metrics later"): thread-safe
// request/residency/catalog counters and gauges, the MetricsSnapshot view,
// and the authenticated GET /metrics endpoint exposing both the Prometheus
// exposition text format and a JSON encoding of the snapshot.
//
// Hard rules honored here:
//
//   - Standalone counters are atomic. Each histogram protects its own sum
//     and bins. Gauges use the scheduler mutex so a scrape never observes
//     a torn residency state.
//   - The endpoint NEVER leaks credentials or filesystem paths: the snapshot
//     carries only counts, public IDs' aggregate sizes and canonical device
//     IDs — never model BaseDir/AbsPath values, engine paths or the API key.
//
// Stdlib-only by contract.
package router

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// routerMetrics is shared by request goroutines, the scheduler and reloads.
type routerMetrics struct {
	routes [len(inferenceRoutes)]routeMetrics
	// requestsTotal counts every inference request that passed the bounded
	// body read and entered admission (the inference endpoints only;
	// /healthz, /v1/models and /metrics are not counted).
	requestsTotal atomic.Uint64
	// requestsSucceeded counts inference requests that completed with a
	// response status < 400 and no observed SSE failure.
	requestsSucceeded atomic.Uint64
	// requestsFailed includes HTTP failures, upstream aborts, explicit
	// SSE failures after a successful header, and client disconnects.
	requestsFailed atomic.Uint64
	// coldLoads counts every scheduler-initiated cold load (one per
	// single-flight coalesced group, not per waiting request).
	coldLoads  atomic.Uint64
	coldLoad   latencyHistogram
	failedLoad latencyHistogram
	// loadFailures counts every loader.Start invocation that returned an
	// error (spawn/readiness failure or an aborted load).
	loadFailures atomic.Uint64
	// evictions counts every scheduler-initiated stop of a resident slot:
	// minimal-LRU eviction, drain-before-switch and idle-TTL unloading.
	// Graceful router Close is NOT an eviction (it stops handles directly).
	evictions atomic.Uint64
	// queueRejects counts admissions rejected because the bounded queue
	// was full (HTTP 429).
	queueRejects atomic.Uint64
	// catalogReloads counts successful atomic catalog hot-reloads.
	catalogReloads        atomic.Uint64
	catalogReloadFailures atomic.Uint64
}

type routeMetrics struct {
	total, failed, canceled, streams, duration atomic.Uint64
	active                                     atomic.Int64
	admission, firstBody, stream               latencyHistogram
}

// EndpointMetrics describes one registered inference route, including requests
// rejected before admission. DurationSeconds sums complete request lifetimes.
type EndpointMetrics struct {
	Path            string            `json:"path"`
	Requests        uint64            `json:"requests"`
	Errors          uint64            `json:"errors"`
	Canceled        uint64            `json:"canceled"`
	Streams         uint64            `json:"streams"`
	Active          int64             `json:"active"`
	DurationSeconds float64           `json:"duration_seconds"`
	Admission       *LatencyHistogram `json:"admission_seconds,omitempty"`
	FirstBody       *LatencyHistogram `json:"first_body_seconds,omitempty"`
	Stream          *LatencyHistogram `json:"stream_seconds,omitempty"`
}

// DeviceMetrics is one bookable device's live capacity gauge triple, taken
// from the resource ledger snapshot. Device is the canonical device ID
// ("host-ram", "cuda:0", ...) and Kind the device class ("ram", "cuda",
// "vulkan") — never a filesystem path.
type DeviceMetrics struct {
	// Device is the canonical device ID.
	Device string `json:"device"`
	// Kind is the device class ("ram", "cuda", "vulkan").
	Kind string `json:"kind"`
	// TotalBytes is the raw device capacity in exact bytes.
	TotalBytes uint64 `json:"total_bytes"`
	// UsableBytes is the bookable capacity after the safety headroom.
	UsableBytes uint64 `json:"usable_bytes"`
	// ReservedBytes is the sum of all active ledger reservations.
	ReservedBytes uint64 `json:"reserved_bytes"`
}

// MetricsSnapshot is one consistent view of the router telemetry: counters
// read atomically, gauges snapshotted under the scheduler mutex, catalog
// counts and per-device ledger gauges. It NEVER carries credentials or
// filesystem paths.
type MetricsSnapshot struct {
	Cluster   *ClusterStatus    `json:"cluster,omitempty"`
	Endpoints []EndpointMetrics `json:"endpoints"`
	// RequestsTotal is the total admitted inference requests.
	RequestsTotal uint64 `json:"requests_total"`
	// RequestsSucceeded is the total requests completed below HTTP 400 without observed SSE errors.
	RequestsSucceeded uint64 `json:"requests_succeeded"`
	// RequestsFailed is the total requests that failed, including explicit SSE errors.
	RequestsFailed uint64 `json:"requests_failed"`
	// ColdLoadsTotal is the total scheduler-started cold loads.
	ColdLoadsTotal uint64            `json:"cold_loads_total"`
	ColdLoad       *LatencyHistogram `json:"cold_load_seconds,omitempty"`
	FailedLoad     *LatencyHistogram `json:"failed_load_seconds,omitempty"`
	// LoadFailuresTotal is the total loader.Start failures/aborts.
	LoadFailuresTotal uint64 `json:"load_failures_total"`
	// EvictionsTotal is the total scheduler-initiated resident stops
	// (eviction, drain-before-switch, idle-TTL unload).
	EvictionsTotal uint64 `json:"evictions_total"`
	// QueueRejectsTotal is the total full-queue rejections (HTTP 429).
	QueueRejectsTotal uint64 `json:"queue_rejects_total"`
	// CatalogReloadsTotal is the total successful catalog hot-reloads.
	CatalogReloadsTotal uint64 `json:"catalog_reloads_total"`
	// CatalogReloadFailuresTotal counts rejected reloads, including errors
	// reading the catalog or external engine configuration before the swap.
	CatalogReloadFailuresTotal uint64 `json:"catalog_reload_failures_total"`

	// MaxLoaded is the configured resident-slot limit.
	MaxLoaded int `json:"max_loaded"`
	// ActiveResidents is the number of ready resident slots.
	ActiveResidents int `json:"active_residents"`
	// LoadingSlots is the number of slots with a cold load in flight.
	LoadingSlots int `json:"loading_slots"`
	// StoppingSlots is the number of slots mid intentional shutdown.
	StoppingSlots int `json:"stopping_slots"`
	// InFlightRequests is the summed in-flight reference count across all
	// slots (including full SSE stream lifetimes).
	InFlightRequests int `json:"in_flight_requests"`
	// QueuedWaiters is the number of queued (not yet admitted) waiters.
	QueuedWaiters int `json:"queued_waiters"`
	// CatalogModelsTotal is the number of catalog entries.
	CatalogModelsTotal int `json:"catalog_models_total"`
	// CatalogModelsProvisioned is the number of provisioned catalog entries.
	CatalogModelsProvisioned int `json:"catalog_models_provisioned"`
	// CatalogModelsVerifying counts local IDs waiting on imported files.
	CatalogModelsVerifying int `json:"catalog_models_verifying"`

	// Devices is the per-device ledger gauge inventory (empty when the
	// router runs without a resource ledger), in deterministic ledger
	// insertion order.
	Devices []DeviceMetrics `json:"devices"`
}

// MetricsSnapshot returns one consistent telemetry view of the router.
func (rt *Router) MetricsSnapshot() MetricsSnapshot {
	snap := MetricsSnapshot{
		RequestsTotal:              rt.metrics.requestsTotal.Load(),
		RequestsSucceeded:          rt.metrics.requestsSucceeded.Load(),
		RequestsFailed:             rt.metrics.requestsFailed.Load(),
		ColdLoadsTotal:             rt.metrics.coldLoads.Load(),
		ColdLoad:                   rt.metrics.coldLoad.snapshot(),
		FailedLoad:                 rt.metrics.failedLoad.snapshot(),
		LoadFailuresTotal:          rt.metrics.loadFailures.Load(),
		EvictionsTotal:             rt.metrics.evictions.Load(),
		QueueRejectsTotal:          rt.metrics.queueRejects.Load(),
		CatalogReloadsTotal:        rt.metrics.catalogReloads.Load(),
		CatalogReloadFailuresTotal: rt.metrics.catalogReloadFailures.Load(),
		Endpoints:                  make([]EndpointMetrics, 0, len(inferenceRoutes)),
		Devices:                    []DeviceMetrics{},
	}

	for i, route := range inferenceRoutes {
		m := &rt.metrics.routes[i]
		snap.Endpoints = append(snap.Endpoints, EndpointMetrics{
			Path: route.path, Requests: m.total.Load(), Errors: m.failed.Load(),
			Canceled: m.canceled.Load(), Streams: m.streams.Load(), Active: m.active.Load(),
			DurationSeconds: float64(m.duration.Load()) / 1e9,
			Admission:       m.admission.snapshot(), FirstBody: m.firstBody.snapshot(), Stream: m.stream.snapshot(),
		})
	}
	// Live gauges: snapshotted cleanly under the scheduler mutex so a
	// scrape never observes a torn residency state.
	s := rt.sched
	s.mu.Lock()
	snap.MaxLoaded = s.cfg.MaxLoaded
	for _, slot := range s.slots {
		switch slot.state {
		case slotLoading:
			snap.LoadingSlots++
		case slotReady:
			snap.ActiveResidents++
			snap.InFlightRequests += slot.inFlight
		case slotStopping:
			snap.StoppingSlots++
		}
	}
	snap.QueuedWaiters = s.queuedCountLocked()
	s.mu.Unlock()

	// Catalog gauges (lock-free atomic snapshot read).
	snap.CatalogModelsTotal, snap.CatalogModelsProvisioned, snap.CatalogModelsVerifying = rt.catalog.counts()

	// Per-device ledger gauges (only when a ledger is configured).
	if s.ledger != nil {
		for _, d := range s.ledger.Snapshot() {
			snap.Devices = append(snap.Devices, DeviceMetrics{
				Device:        string(d.ID),
				Kind:          string(d.Kind),
				TotalBytes:    d.TotalBytes,
				UsableBytes:   d.UsableBytes,
				ReservedBytes: d.ReservedBytes,
			})
		}
	}
	return snap
}

// statusRecorder records the response status code written through it, so
// the inference handler can classify each request as succeeded/failed.
//
// It deliberately stays transparent to the net/http wrapping protocol:
// WriteHeader records the FIRST status written, Write passes through
// untouched, Flush delegates to the underlying writer, and Unwrap exposes
// the wrapped writer so http.ResponseController (used internally by
// httputil.ReverseProxy) can still reach Flush/Hijack on it — SSE streaming
// and client-cancellation propagation must never regress through the
// telemetry wrapper.
type statusRecorder struct {
	http.ResponseWriter
	ctx           context.Context // incoming request, valid until the handler returns
	status        int
	admitted      bool
	metrics       *routeMetrics
	started       time.Time
	streamStarted time.Time
	wroteBody     bool
	replyBytes    int64
	sse           *streamOutcome
	lostEngine    bool // lost the local engine after a successful upgrade
}

// With immediate proxy flushing, a client can read Content-Length bytes
// and close before the handler unwinds. Only a complete fixed-length reply
// can override a canceled context. Never infer completion from a 200 alone.
func (r *statusRecorder) clientCanceled(completed bool) bool {
	if r.ctx == nil || r.ctx.Err() == nil {
		return false
	}
	if !completed || r.replyBytes == 0 {
		return true
	}
	length, err := strconv.ParseInt(r.Header().Get("Content-Length"), 10, 64)
	return err != nil || length != r.replyBytes
}

func (r *statusRecorder) beginStream() {
	r.streamStarted = time.Now()
	r.metrics.streams.Add(1)
}

// WriteHeader records the status (first write wins) and forwards it.
func (r *statusRecorder) WriteHeader(code int) {
	r.recordStatus(code)
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) recordStatus(code int) {
	if r.status == 0 && code >= 200 {
		mediaType, _, _ := strings.Cut(r.Header().Get("Content-Type"), ";")
		if code < 300 && r.metrics != nil && strings.EqualFold(strings.TrimSpace(mediaType), "text/event-stream") {
			r.beginStream()
			if len(r.Header().Values("Content-Encoding")) == 0 {
				r.sse = &streamOutcome{}
			}
		}
		r.status = code
	}
}

// Write records an implicit 200 OK if WriteHeader has not been called yet.
func (r *statusRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.recordStatus(http.StatusOK)
	}
	// A disconnect during the final Write can follow delivery of its last
	// byte. A disconnect before that Write is still a cancellation.
	success := r.status >= 200 && r.status < 300
	count := success && r.streamStarted.IsZero() && r.ctx != nil && r.ctx.Err() == nil
	n, err := r.ResponseWriter.Write(p)
	if count && err == nil {
		r.replyBytes += int64(n)
	}
	// Record first body before examining SSE events. A heartbeat counts.
	if !r.wroteBody && n > 0 && success && r.metrics != nil && !r.started.IsZero() {
		r.wroteBody = true
		r.metrics.firstBody.observe(time.Since(r.started))
	}
	if r.sse != nil {
		r.sse.observe(p[:n])
	}
	return n, err
}

// Flush delegates to the underlying writer when it supports flushing (the
// SSE streaming path: ARCHITECTURE.md §9 "Stream SSE without response
// buffering").
func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Unwrap returns the wrapped ResponseWriter (http.ResponseController
// protocol).
func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

// ---------------------------------------------------------------------------
// Prometheus exposition text format.
// ---------------------------------------------------------------------------

// promEscapeLabel escapes a label value per the Prometheus text exposition
// format (backslash, double quote and newline).
func promEscapeLabel(v string) string {
	v = strings.ReplaceAll(v, `\`, `\\`)
	v = strings.ReplaceAll(v, `"`, `\"`)
	v = strings.ReplaceAll(v, "\n", `\n`)
	return v
}

// renderPrometheusMetrics renders one snapshot in the Prometheus text
// exposition format (text/plain; version=0.0.4). Every metric carries its
// # HELP and # TYPE header; labeled device gauges emit one sample line per
// ledger device. The output is deterministic.
func renderPrometheusMetrics(s MetricsSnapshot) string {
	var b strings.Builder

	writeCounter := func(name, help string, value uint64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s counter\n%s %d\n", name, help, name, name, value)
	}
	writeGauge := func(name, help string, value int) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s gauge\n%s %d\n", name, help, name, name, value)
	}
	writeDeviceGauge := func(name, help string, pick func(DeviceMetrics) uint64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s gauge\n", name, help, name)
		for _, d := range s.Devices {
			fmt.Fprintf(&b, "%s{device=\"%s\",kind=\"%s\"} %d\n",
				name, promEscapeLabel(d.Device), promEscapeLabel(d.Kind), pick(d))
		}
	}

	writeCounter("llmmgr_router_requests_total", "Total inference requests admitted by the router.", s.RequestsTotal)
	writeCounter("llmmgr_router_requests_succeeded_total", "Total inference requests completed below HTTP 400 without observed SSE errors.", s.RequestsSucceeded)
	writeCounter("llmmgr_router_requests_failed_total", "Total inference requests that failed, including explicit SSE errors.", s.RequestsFailed)
	writeCounter("llmmgr_router_cold_loads_total", "Total scheduler-started cold loads.", s.ColdLoadsTotal)
	writeCounter("llmmgr_router_load_failures_total", "Total engine cold-load failures or aborts.", s.LoadFailuresTotal)
	writeCounter("llmmgr_router_evictions_total", "Total scheduler-initiated resident stops (eviction, drain, idle TTL).", s.EvictionsTotal)
	writeCounter("llmmgr_router_queue_rejects_total", "Total admissions rejected because the queue was full.", s.QueueRejectsTotal)
	writeCounter("llmmgr_router_catalog_reloads_total", "Total successful catalog hot-reloads.", s.CatalogReloadsTotal)
	writeCounter("llmmgr_router_catalog_reload_failures_total", "Total failed catalog hot-reloads.", s.CatalogReloadFailuresTotal)

	writeGauge("llmmgr_router_max_loaded", "Configured resident-slot limit.", s.MaxLoaded)
	writeGauge("llmmgr_router_active_residents", "Number of ready resident slots.", s.ActiveResidents)
	writeGauge("llmmgr_router_loading_slots", "Number of slots with a cold load in flight.", s.LoadingSlots)
	writeGauge("llmmgr_router_stopping_slots", "Number of slots mid intentional shutdown.", s.StoppingSlots)
	writeGauge("llmmgr_router_in_flight_requests", "Summed in-flight references across all slots.", s.InFlightRequests)
	writeGauge("llmmgr_router_queued_waiters", "Number of queued (not yet admitted) waiters.", s.QueuedWaiters)
	writeGauge("llmmgr_router_catalog_models", "Number of catalog entries.", s.CatalogModelsTotal)
	writeGauge("llmmgr_router_catalog_models_provisioned", "Number of provisioned catalog entries.", s.CatalogModelsProvisioned)
	writeGauge("llmmgr_router_catalog_models_verifying", "Catalog entries awaiting imported file verification.", s.CatalogModelsVerifying)

	writeDeviceGauge("llmmgr_router_device_total_bytes", "Total device capacity in bytes.", func(d DeviceMetrics) uint64 { return d.TotalBytes })
	writeDeviceGauge("llmmgr_router_device_usable_bytes", "Bookable device capacity in bytes after the safety headroom.", func(d DeviceMetrics) uint64 { return d.UsableBytes })
	writeDeviceGauge("llmmgr_router_device_reserved_bytes", "Reserved device bytes across all active reservations.", func(d DeviceMetrics) uint64 { return d.ReservedBytes })

	for _, metric := range []struct {
		name, kind, help string
		value            func(EndpointMetrics) any
	}{
		{"requests_total", "counter", "Inference attempts.", func(m EndpointMetrics) any { return m.Requests }},
		{"errors_total", "counter", "Failed or interrupted attempts.", func(m EndpointMetrics) any { return m.Errors }},
		{"canceled_total", "counter", "Client cancellations.", func(m EndpointMetrics) any { return m.Canceled }},
		{"streams_total", "counter", "SSE responses and WebSocket sessions started.", func(m EndpointMetrics) any { return m.Streams }},
		{"active", "gauge", "Active inference requests.", func(m EndpointMetrics) any { return m.Active }},
		{"duration_seconds_total", "counter", "Cumulative request duration including streaming.", func(m EndpointMetrics) any { return m.DurationSeconds }},
	} {
		name := "llmmgr_router_endpoint_" + metric.name
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s %s\n", name, metric.help, name, metric.kind)
		for _, m := range s.Endpoints {
			fmt.Fprintf(&b, "%s{endpoint=%q} %v\n", name, m.Path, metric.value(m))
		}
	}
	renderLatencyMetrics(&b, s)
	return b.String()
}

// handleMetrics serves GET /metrics (ARCHITECTURE.md §9: "Add /metrics
// later"): the Prometheus exposition text format by default, and the JSON
// encoding of MetricsSnapshot when ?format=json is present or the Accept
// header contains application/json. The route is bearer-protected like the
// rest of the authenticated surface; the output never leaks credentials or
// filesystem paths.
func (rt *Router) handleMetrics(w http.ResponseWriter, r *http.Request) {
	snap := rt.MetricsSnapshot()
	if r.URL.Query().Get("format") == "json" ||
		strings.Contains(r.Header.Get("Accept"), "application/json") {
		if r.URL.Query().Get("cluster") == "1" && localMetricsRequest(r) {
			snap.Cluster = rt.ClusterStatus()
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(snap)
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(renderPrometheusMetrics(snap)))
}
