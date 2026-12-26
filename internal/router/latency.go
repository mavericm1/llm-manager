package router

import (
	"fmt"
	"strings"
	"sync/atomic"
	"time"
)

// Disjoint bins cost one increment per observation. Convert to cumulative
// buckets at scrape time, deriving Count from those same reads so a live
// scrape never sees a smaller +Inf count than a finite bucket.
var latencyBounds = [...]time.Duration{
	time.Millisecond, 5 * time.Millisecond, 25 * time.Millisecond, 100 * time.Millisecond,
	250 * time.Millisecond, 500 * time.Millisecond, time.Second, 2 * time.Second,
	5 * time.Second, 10 * time.Second, 30 * time.Second, time.Minute,
	2 * time.Minute, 5 * time.Minute,
}

type latencyHistogram struct {
	bins  [len(latencyBounds) + 1]atomic.Uint64
	nanos atomic.Uint64
}

func (h *latencyHistogram) observe(d time.Duration) {
	i := 0
	for i < len(latencyBounds) && d > latencyBounds[i] {
		i++
	}
	h.nanos.Add(uint64(d))
	h.bins[i].Add(1)
}

// LatencyHistogram contains cumulative counts at finite upper bounds in
// seconds. Count also includes samples above the last bound.
type LatencyHistogram struct {
	Count      uint64          `json:"count"`
	SumSeconds float64         `json:"sum_seconds"`
	Buckets    []LatencyBucket `json:"buckets"`
}

type LatencyBucket struct {
	LE    float64 `json:"le"`
	Count uint64  `json:"count"`
}

func (h *latencyHistogram) snapshot() *LatencyHistogram {
	var counts [len(latencyBounds)]uint64
	var total uint64
	for i := range latencyBounds {
		total += h.bins[i].Load()
		counts[i] = total
	}
	total += h.bins[len(latencyBounds)].Load()
	if total == 0 {
		return nil
	}
	snap := &LatencyHistogram{Count: total, SumSeconds: float64(h.nanos.Load()) / 1e9, Buckets: make([]LatencyBucket, len(latencyBounds))}
	for i, bound := range latencyBounds {
		snap.Buckets[i] = LatencyBucket{LE: bound.Seconds(), Count: counts[i]}
	}
	return snap
}

// Emit only observed series. The endpoint is always a registered route,
// independent of any model, query string, session or worker identifier.
func renderLatencyMetrics(b *strings.Builder, snap MetricsSnapshot) {
	header := func(name, help string) {
		fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	}
	write := func(name, endpoint string, h *LatencyHistogram) {
		if h == nil {
			return
		}
		var labels, prefix string
		if endpoint != "" {
			label := fmt.Sprintf("endpoint=%q", endpoint)
			labels, prefix = "{"+label+"}", label+","
		}
		for _, bucket := range h.Buckets {
			fmt.Fprintf(b, "%s_bucket{%sle=\"%g\"} %d\n", name, prefix, bucket.LE, bucket.Count)
		}
		fmt.Fprintf(b, "%s_bucket{%sle=\"+Inf\"} %d\n", name, prefix, h.Count)
		fmt.Fprintf(b, "%s_sum%s %g\n%s_count%s %d\n", name, labels, h.SumSeconds, name, labels, h.Count)
	}

	const cold = "llmmgr_router_cold_load_seconds"
	header(cold, "Time spent in each local engine start, including failed and canceled starts.")
	write(cold, "", snap.ColdLoad)
	for _, metric := range []struct {
		suffix, help string
		value        func(EndpointMetrics) *LatencyHistogram
	}{
		{"admission", "Time to acquire a local engine lease, including queueing and cold loads.", func(m EndpointMetrics) *LatencyHistogram { return m.Admission }},
		{"first_body", "Time from request start to the first nonempty 2xx response body write.", func(m EndpointMetrics) *LatencyHistogram { return m.FirstBody }},
		{"stream", "Lifetime of SSE responses and WebSocket sessions, including interrupted streams.", func(m EndpointMetrics) *LatencyHistogram { return m.Stream }},
	} {
		name := "llmmgr_router_endpoint_" + metric.suffix + "_seconds"
		header(name, metric.help)
		for _, endpoint := range snap.Endpoints {
			write(name, endpoint.Path, metric.value(endpoint))
		}
	}
}
