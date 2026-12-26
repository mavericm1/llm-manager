package tui

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/router"
)

func TestRenderMetricsTimings(t *testing.T) {
	if strings.Contains(renderMetricsSnapshot(router.MetricsSnapshot{}), "Mean timings") {
		t.Fatal("older routers and empty snapshots should omit the section")
	}
	got := renderMetricsSnapshot(router.MetricsSnapshot{
		ColdLoad:   &router.LatencyHistogram{SumSeconds: 4.5, Count: 2},
		FailedLoad: &router.LatencyHistogram{SumSeconds: .03, Count: 1},
		Endpoints: []router.EndpointMetrics{
			{Path: "/v1/messages", Admission: &router.LatencyHistogram{SumSeconds: .001, Count: 10}, FirstBody: &router.LatencyHistogram{SumSeconds: .45, Count: 3}},
			{Path: "/v1/realtime", Stream: &router.LatencyHistogram{SumSeconds: 14, Count: 1}},
			{Path: "/unused", FirstBody: &router.LatencyHistogram{}},
		},
	})
	for _, want := range []string{"Mean timings since startup (samples)", "Engine start 2.25s (2)", "Failed start 30ms (1)", "/v1/messages\n  admission <1ms (10) · first body 150ms (3)", "/v1/realtime\n  stream 14s (1)"} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in %q", want, got)
		}
	}
	if strings.Contains(got, "/unused") {
		t.Fatal("rendered a route with no timing observations")
	}
}
