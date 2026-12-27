package tui

import (
	"context"
	"net"
	"net/netip"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/router"
)

func TestDashboardReturnsDuringInstanceRefresh(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.server.Running, m.server.Address = true, "0.0.0.0:8080"
	m.dash.ips = testRouterIPs()
	pending := m.refreshInstances()
	m.tab = TabDashboard
	if m.refreshInstances() != nil {
		t.Fatal("overlapping instance refresh")
	}
	_, retry := m.Update(pending())
	if !slices.Equal(m.dash.ips, testRouterIPs()) || retry == nil {
		t.Fatal("background result cleared dashboard addresses or delayed discovery")
	}
	if _, cmd := m.Update(retry()); cmd != nil || m.instancesRefreshing {
		t.Fatal("interface discovery did not settle")
	}
	m.server.Address = "127.0.0.1:8080"
	if _, cmd := m.Update(m.refreshInstances()()); cmd != nil || len(m.dash.ips) != 0 {
		t.Fatal("loopback listener retained or rediscovered LAN addresses")
	}
}

func testRouterIPs() []interfaceIP {
	return []interfaceIP{
		{"eth0", netip.MustParseAddr("fd00::4")},
		{"eth0", netip.MustParseAddr("192.168.1.2")},
		{"eth1", netip.MustParseAddr("192.168.1.2")},
		{"eth0", netip.MustParseAddr("fe80::1")},
		{"eth0", netip.MustParseAddr("127.0.0.1")},
		{"docker0", netip.MustParseAddr("172.17.0.1")},
		{"tailscale0", netip.MustParseAddr("fd7a:115c:a1e0::1")},
		{"tailscale0", netip.MustParseAddr("100.80.1.2")},
	}
}

func TestRouterURLs(t *testing.T) {
	v4 := []clientURL{{"Local", "http://127.0.0.1:12345"}, {"LAN", "http://192.168.1.2:12345"}, {"Tailscale", "http://100.80.1.2:12345"}}
	for _, tc := range []struct {
		bind string
		want []clientURL
	}{
		{"0.0.0.0:12345", v4},
		{"[::]:12345", append(slices.Clone(v4), clientURL{"LAN", "http://[fd00::4]:12345"}, clientURL{"Tailscale", "http://[fd7a:115c:a1e0::1]:12345"}, clientURL{"Local", "http://[::1]:12345"})},
		{"127.0.0.2:9012", []clientURL{{"Local", "http://127.0.0.2:9012"}}},
		{"[::1]:9900", []clientURL{{"Local", "http://[::1]:9900"}}},
		{"[fd00::4]:9900", []clientURL{{"Client", "http://[fd00::4]:9900"}}},
		{"192.168.1.2:12345", []clientURL{{"Client", "http://192.168.1.2:12345"}}},
		{"localhost:9911", []clientURL{{"Local", "http://localhost:9911"}}},
		{"bad", nil},
		{"[::]:0", nil}, {"0.0.0.0:0", nil},
		{":12345", routerURLs("[::]:12345", testRouterIPs())},
	} {
		// Only wildcard listeners expand to multiple URLs with this
		// fixture. Explicit addresses must skip interface enumeration.
		if needsRouterInterfaces(tc.bind) != (len(tc.want) > 1) {
			t.Errorf("wrong interface discovery policy for %q", tc.bind)
		}
		if got := routerURLs(tc.bind, testRouterIPs()); !slices.Equal(got, tc.want) {
			t.Errorf("%s: got %v, want %v", tc.bind, got, tc.want)
		}
	}
}

type displayListener struct{ net.Listener }

func (displayListener) Addr() net.Addr { return &net.TCPAddr{IP: net.IPv6zero, Port: 18081} }

func TestDashboardRouterURLs(t *testing.T) {
	for _, detached := range []bool{false, true} {
		m := newTestModel(t, TabDashboard)
		rt := m.rt
		rt.serverRunning = true
		rt.ln = displayListener{}
		if detached {
			rt.ln = nil
			rt.detachedServer = &DetachedSession{Address: "[::]:18081", PID: 1234}
			rt.catalogCount, rt.provisionedCount = 41, 38
			rt.detachedMetrics = router.MetricsSnapshot{CatalogModelsTotal: 41, CatalogModelsProvisioned: 38, ActiveResidents: 1, MaxLoaded: 3, Cluster: &router.ClusterStatus{Role: "mesh", Nodes: make([]router.ClusterNode, 2), Models: make([]router.ClusterModel, 55)}}
		}
		m.refreshServerStatus()
		m.instances = rt.ListInstances(context.Background())
		m.dash.ips = testRouterIPs()
		const endpoint = "http://127.0.0.1:18081"
		if len(m.instances) != 1 || m.instances[0].Endpoint != endpoint {
			t.Fatalf("instances: %+v", m.instances)
		}
		for _, size := range [][2]int{{120, 32}, {80, 24}, {40, 24}, {60, 24}, {96, 24}, {100, 24}} {
			m.width, m.height = size[0], size[1]
			view := ansiSGR.ReplaceAllString(m.View(), "")
			want := []string{"SERVE running", "0 model runs", "Bind: [::]:18081", "Local: " + endpoint, "LAN: http://192.168.1.2:18081", "Tailscale: http://100.80.1.2:18081", "endpoint: " + endpoint}
			if detached {
				want = append(want, "2 nodes", "55 cluster models", "Local catalog: 41 · 38 provisioned", "Local resident: 1/3")
			} else if strings.Contains(view, "cluster models") {
				t.Fatal(view)
			}
			for _, w := range want {
				if !strings.Contains(view, w) {
					t.Fatalf("missing %q in %s", w, view)
				}
			}
			if strings.Contains(view, "http://[::]") || strings.Count(view, endpoint) < 3 {
				t.Fatal(view)
			}
		}
		m.width = 40
		m.showMetrics()
		if !strings.Contains(m.modal.(*viewerModal).text, "http://[fd7a:115c:a1e0::1]:18081") {
			t.Fatal("missing IPv6 URL")
		}
	}
}

func TestDashboardUnavailableMetricsAndDirectRuns(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.rt.serverRunning = true
	m.rt.detachedServer = &DetachedSession{Address: "[::1]:8888"}
	m.rt.metricsUnavailable = true
	m.refreshServerStatus()
	m.dash.ips = testRouterIPs()
	m.instances = append(m.rt.ListInstances(context.Background()), InstanceInfo{Source: "tui-run", InstanceID: "direct"})
	view := m.View()
	for _, s := range []string{"Metrics unavailable", "1 model run", "http://[::1]:8888"} {
		if !strings.Contains(view, s) {
			t.Fatal(view)
		}
	}
	for _, s := range []string{"Local catalog: 0", "Local resident: 0", "LAN:", "Tailscale:"} {
		if strings.Contains(view, s) {
			t.Fatal(view)
		}
	}
}

func TestRouterDiagnosticsLayout(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.server = ServerStatus{Running: true, Address: "[::]:18081", LastError: "startup failed", Metrics: router.MetricsSnapshot{LoadFailuresTotal: 2}}
	m.dash.ips = testRouterIPs()
	m.dash.probe = "healthz: HTTP 200\nmodels: HTTP 200"
	m.instances = []InstanceInfo{{InstanceID: "first"}, {InstanceID: "second"}}
	for _, size := range [][2]int{{120, 32}, {80, 40}} {
		m.width, m.height = size[0], size[1]
		view := m.View()
		for _, w := range []string{"load failures: 2", "last error: startup failed", "healthz: HTTP 200", "models: HTTP 200", "Local catalog:"} {
			if !strings.Contains(view, w) {
				t.Fatalf("missing %s in %s", w, view)
			}
		}
	}
	y := selectedRowY(t, m.View(), "first")
	m = updateMouse(t, m, mousePress(5, y+1))
	if m.dash.cursor != 1 {
		t.Fatal("mouse missed second instance")
	}
}

func TestRouterInterfacePriority(t *testing.T) {
	ips := []interfaceIP{
		{"eth0", netip.MustParseAddr("203.0.113.1")},
		{"wg0", netip.MustParseAddr("10.0.0.1")},
		{"podman0", netip.MustParseAddr("10.0.0.2")},
		{"utun2", netip.MustParseAddr("10.0.0.3")},
		{"utun1", netip.MustParseAddr("100.80.1.2")},
		{"eth1", netip.MustParseAddr("192.168.1.2")},
	}
	want := []clientURL{{"Local", "http://127.0.0.1:12345"}, {"LAN", "http://192.168.1.2:12345"}, {"Tailscale", "http://100.80.1.2:12345"}, {"LAN", "http://203.0.113.1:12345"}}
	if got := routerURLs("0.0.0.0:12345", ips); !slices.Equal(got, want) {
		t.Fatal(got)
	}
}

func TestProbeBelongsToListener(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.rt.serverRunning = true
	m.rt.ln = displayListener{}
	m.refreshServerStatus()
	m.dash.probe = "healthz: HTTP 200"
	m.refreshServerStatus()
	if m.dash.probe == "" {
		t.Fatal("ordinary refresh lost probe")
	}
	// Simulate a restart at the same address before the probe completes.
	_ = m.probeServer()
	defer m.jobs.CancelAll()
	m.rt.startedAt = time.Now()
	m.refreshServerStatus()
	if m.dash.probe != "" {
		t.Fatal("restart retained previous probe")
	}
	if len(m.pending) != 1 {
		t.Fatal("expected one pending probe")
	}
	for _, complete := range m.pending {
		complete("stale", nil)
	}
	if m.dash.probe != "" {
		t.Fatal("late probe reached replacement listener")
	}
}
