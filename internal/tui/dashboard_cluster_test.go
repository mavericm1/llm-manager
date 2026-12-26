package tui

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestClusterSettingsAndLaunchForm(t *testing.T) {
	const secret = "private-cluster-value"
	t.Setenv("LLMMGR_CLUSTER_TOKEN", secret)
	m := newTestModel(t, TabConfig)
	m.Update(key('C'))
	f := m.modal.(*formModal)
	var role, join *formField
	for i := range f.fields {
		field := &f.fields[i]
		switch field.Label {
		case "cluster.role":
			role = field
		case "cluster.prefix_worker_models":
			field.value = true
		case "cluster.join":
			join = field
		case "router.bind":
			field.input.SetValue("127.0.0.1:0")
		case "engine.channel":
			t.Fatal("unrelated fields in router editor")
		}
	}
	if role == nil || join == nil {
		t.Fatal("missing cluster fields")
	}
	f.findField("cluster.replicate_on_busy").value = true
	role.idx = 2
	join.input.SetValue("http://secret@example.com")
	if _, closed := f.submitForm(m); closed {
		t.Fatal("saved credentials in URL")
	}
	join.input.SetValue("http://127.0.0.1:9010")
	if _, closed := f.submitForm(m); !closed {
		t.Fatal("valid worker failed")
	}
	if err := m.svc.ReloadConfig(); err != nil {
		t.Fatal(err)
	}
	cfg := m.svc.GetConfig()
	if !cfg.Cluster.PrefixWorkerModels || !cfg.Cluster.ReplicateOnBusy || cfg.Cluster.Role != "worker" || cfg.Cluster.Join != "http://127.0.0.1:9010" || cfg.Router.Bind != "127.0.0.1:0" || cfg.Download.Concurrent == 0 {
		t.Fatal(cfg)
	}
	data, err := os.ReadFile(m.svc.Paths().ConfigFile())
	if err != nil || strings.Contains(string(data), secret) || strings.Contains(m.viewConfig(), secret) {
		t.Fatal("config read failed or exposed a credential")
	}
	m.modal = nil
	m.Update(key('c'))
	if m.tab != TabDashboard || !m.dash.cluster || !strings.Contains(m.View(), "Saved defaults") {
		t.Fatal(m.View())
	}
	m.Update(key('S'))
	f = m.modal.(*formModal)
	if !f.findField("cluster.prefix_worker_models").value || !f.findField("cluster.replicate_on_busy").value || !strings.Contains(f.view(120, 40), cfg.Cluster.Join) || strings.Contains(f.view(120, 40), secret) {
		t.Fatal("launch form did not preserve safe defaults")
	}
}

func TestClusterRuntimeMonitorAndReattach(t *testing.T) {
	t.Setenv("LLMMGR_CLUSTER_TOKEN", "test-cluster-key")
	t.Setenv("LLMMGR_API_KEY", "test-client-key")
	svc, master := newTestRuntime(t)
	cfg := svc.GetConfig()
	cfg.Router.Bind = "127.0.0.1:0"
	cfg.Cluster.Role = "master"
	if err := svc.SaveConfig(&cfg); err != nil {
		t.Fatal(err)
	}
	if err := master.StartServer(t.Context(), ServerStartOpts{}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = master.StopServer(context.Background()) }()
	address := master.ServerStatus().Address
	_, worker := newTestRuntime(t)
	zero := 0
	if err := worker.StartServer(t.Context(), ServerStartOpts{Port: &zero, Cluster: &config.ClusterConfig{Role: "worker", Join: "http://" + address}}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = worker.StopServer(context.Background()) }()
	until := time.Now().Add(4 * time.Second)
	for !worker.ServerStatus().Metrics.Cluster.Registered {
		if time.Now().After(until) {
			t.Fatal("worker failed to join")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if c := master.ServerStatus().Metrics.Cluster; c.Role != "master" || len(c.Nodes) != 2 {
		t.Fatal(c)
	}
	// Simulate the verified session recorded by a CLI process.
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	sess := DetachedSession{ID: "cli-serve-test", Kind: SessionKindServe, PID: os.Getpid(), ProcStartTime: start, Address: address, AuthEnabled: true, External: true, StartedAt: nowRFC3339()}
	if err := UpsertSession(svc.Paths(), sess); err != nil {
		t.Fatal(err)
	}
	observer := NewRuntimeManager(svc)
	if observer.Reattach(t.Context()).Server == nil {
		t.Fatal("did not reattach")
	}
	c := observer.ServerStatus().Metrics.Cluster
	if c == nil || len(c.Nodes) != 2 || c.Nodes[1].Address != worker.ServerStatus().Address {
		t.Fatal(c)
	}
	if err := worker.StopServer(t.Context()); err != nil {
		t.Fatal(err)
	}
	observer.RefreshDetached(t.Context())
	if got := observer.ServerStatus().Metrics.Cluster; got == nil || len(got.Nodes) != 1 {
		t.Fatal("worker still visible", got)
	}
	if _, ok := fetchMetricsSnapshot(t.Context(), address, "wrong"); ok {
		t.Fatal("accepted a wrong API key")
	}
}

func TestClusterDashboardNavigation(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 90, 26
	c := &router.ClusterStatus{Role: "master", Nodes: []router.ClusterNode{{Address: "local", MaxLoaded: 1}, {Address: "10.0.0.2:8080", MaxLoaded: 2, Occupied: 1, Queued: 3, Active: 2, AgeSeconds: 4}}, Models: []router.ClusterModel{{ID: "org/model", Status: router.StatusReady, Ready: []string{"10.0.0.2:8080"}, Providers: []string{"local", "10.0.0.2:8080"}}}}
	m.server.Running = true
	m.server.Metrics.Cluster = c
	m.Update(key('c'))
	view := m.View()
	for _, want := range []string{"2 nodes", "10.0.0.2:8080", "org/model", "4s ago", "1/2"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %s in %s", want, view)
		}
	}
	y := selectedRowY(t, view, "local")
	updateMouse(t, m, mousePress(5, y+1))
	if m.dash.clusterCursor != 1 || m.dash.cursor != 0 {
		t.Fatal("wrong row")
	}
	m.Update(key('v'))
	if view = m.View(); !strings.Contains(view, "available on") || !strings.Contains(view, "org/model") {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.modal == nil {
		t.Fatal("missing model details")
	}
	m.modal = nil
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.dash.cluster {
		t.Fatal("Esc did not leave monitor")
	}
}

func TestClusterCredentialEditorAndWarnings(t *testing.T) {
	for _, env := range []string{"LLMMGR_API_KEY", config.DefaultRouterAPIKeyEnv, "LLMMGR_ROUTER_API_KEY", "LLMMGR_CLUSTER_TOKEN"} {
		t.Setenv(env, "")
	}
	m := newTestModel(t, TabConfig)
	m.Update(key('C'))
	f := m.modal.(*formModal)
	f.findField("cluster.role").idx = 1
	if strings.Contains(f.note(f), "Warning") {
		t.Fatal("local warning")
	}
	f.findField("router.bind").input.SetValue("0.0.0.0:8080")
	if note := f.note(f); !strings.Contains(note, "Warning") || !strings.Contains(note, "API key and cluster token") {
		t.Fatal(note)
	}
	f.findField("cluster.role").idx = 3
	if note := f.note(f); !strings.Contains(note, "API key and cluster token") {
		t.Fatal(note)
	}
	f.findField("cluster.role").idx = 1
	f.findField("router_api_key").input.SetValue("private-key")
	f.findField("cluster_token").input.SetValue("private-token")
	if strings.Contains(f.note(f), "Warning") || strings.Contains(f.view(120, 40), "private-") {
		t.Fatal("unexpected warning or disclosed key")
	}
	if _, ok := f.submitForm(m); !ok {
		t.Fatal("save failed")
	}
	if m.statusIsErr || m.statusMsg != "config.toml saved" {
		t.Fatalf("unexpected save status: err=%v msg=%q", m.statusIsErr, m.statusMsg)
	}
	p := m.svc.Paths()
	saved, err := p.LoadCredentials()
	if err != nil || saved.APIKey != "private-key" || saved.ClusterToken != "private-token" {
		t.Fatal("credentials not saved")
	}
	data, err := os.ReadFile(p.ConfigFile())
	if err != nil || strings.Contains(string(data)+m.viewConfig(), "private-") {
		t.Fatal("credentials in config or view")
	}
	m.modal = nil
	m.openServeForm()
	f = m.modal.(*formModal)
	if f.findField("cluster-token").text() != "" || strings.Contains(f.note(f), "Warning") {
		t.Fatal("launch should use saved defaults")
	}
	f.findField("cluster-token").input.SetValue("private-override")
	if strings.Contains(f.view(120, 40), "private-") {
		t.Fatal("override visible")
	}
	// Saving credentials while the router is running should surface the restart notice.
	m.modal = nil
	m.server.Running = true
	m.routerConfigForm(true)
	f = m.modal.(*formModal)
	if strings.Contains(f.view(120, 40), "private-") {
		t.Fatal("saved values visible")
	}
	f.findField("cluster_token").input.SetValue("private-token-2")
	if _, ok := f.submitForm(m); !ok {
		t.Fatal("save while running failed")
	}
	if m.statusIsErr || !strings.Contains(m.statusMsg, "restart the router") {
		t.Fatalf("expected restart notice, got err=%v msg=%q", m.statusIsErr, m.statusMsg)
	}
	// External modification after opening the form must still be rejected as stale.
	m.modal = nil
	m.routerConfigForm(true)
	f = m.modal.(*formModal)
	if err := p.SaveCredentials(config.RouterCredentials{APIKey: "private-key", ClusterToken: "external-token"}); err != nil {
		t.Fatal(err)
	}
	f.findField("cluster_token").input.SetValue("stale-token")
	if _, ok := f.submitForm(m); !ok {
		t.Fatal("stale submit should invoke handler")
	}
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "credentials.toml changed") {
		t.Fatalf("expected stale credentials error, got err=%v msg=%q", m.statusIsErr, m.statusMsg)
	}
	// Reopening and clearing both credentials on a non-loopback bind saves cleanly and warns.
	m.modal = nil
	m.server.Running = false
	m.routerConfigForm(true)
	f = m.modal.(*formModal)
	f.findField("router_api_key").input.SetValue("")
	f.findField("cluster_token").input.SetValue("")
	if _, ok := f.submitForm(m); !ok {
		t.Fatal("clear submit failed")
	}
	if m.statusIsErr || !strings.Contains(m.statusMsg, "Saved · Warning") {
		t.Fatalf("expected saved warning status, got err=%v msg=%q", m.statusIsErr, m.statusMsg)
	}
	if saved, err = p.LoadCredentials(); err != nil || saved != (config.RouterCredentials{}) || !strings.Contains(m.viewConfig(), "Warning") {
		t.Fatal("clear failed")
	}
	// Empty ClusterRole behaves like standalone and does not warn on cluster token syntax.
	emptyRoleCfg := config.DefaultConfig()
	emptyRoleCfg.Cluster.Role = ""
	if note := credentialNote(*emptyRoleCfg, config.RouterCredentials{APIKey: "k", ClusterToken: "k"}, nil); strings.HasPrefix(note, "Warning") {
		t.Fatalf("unexpected warning for omitted role: %q", note)
	}
}

func TestLocalRouterClientsIgnoreHTTPProxyAndRedirects(t *testing.T) {
	proxyHit := false
	decoy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyHit = true
		http.Error(w, "unexpected proxy/redirect hit", http.StatusForbidden)
	}))
	defer decoy.Close()

	t.Setenv("HTTP_PROXY", decoy.URL)
	t.Setenv("http_proxy", decoy.URL)
	t.Setenv("NO_PROXY", "")
	t.Setenv("no_proxy", "")

	const secret = "local-router-secret"
	routerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+secret {
			http.Error(w, "missing auth", http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"demo","status":"ready"}]}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
		case "/redirect":
			http.Redirect(w, r, decoy.URL+"/leak", http.StatusFound)
		default:
			http.NotFound(w, r)
		}
	}))
	defer routerSrv.Close()

	models, err := queryOpenAIModels(routerSrv.URL, secret, true)
	if err != nil || len(models) != 1 || models[0].ID != "demo" {
		t.Fatalf("queryOpenAIModels(direct=true) = (%+v, %v), want [demo]", models, err)
	}

	ch := make(chan inferStreamEvent, 8)
	go streamChatCompletion(context.Background(), routerSrv.URL, secret, true, map[string]any{"model": "demo"}, ch)
	var gotDelta string
	for ev := range ch {
		if ev.err != nil {
			t.Fatalf("streamChatCompletion(direct=true) err: %v", ev.err)
		}
		gotDelta += ev.delta
	}
	if gotDelta != "ok" {
		t.Fatalf("streamChatCompletion delta = %q, want ok", gotDelta)
	}

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, routerSrv.URL+"/redirect", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+secret)
	resp, err := localRouterHTTPClient(2 * time.Second).Do(req)
	if err != nil {
		t.Fatalf("localRouterHTTPClient redirect probe: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusFound {
		t.Fatalf("redirect status = %d, want 302 (no follow)", resp.StatusCode)
	}
	if proxyHit {
		t.Fatal("local router client sent request to HTTP_PROXY or redirect target")
	}
}

func TestConcurrentCredentialSavesSerialized(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	initial := config.RouterCredentials{APIKey: "initial-key", ClusterToken: "initial-token"}
	if err := paths.SaveCredentials(initial); err != nil {
		t.Fatal(err)
	}
	cfg1 := config.DefaultConfig()
	cfg2 := config.DefaultConfig()
	svc1, err := NewService(ServiceConfig{Paths: paths, Config: cfg1})
	if err != nil {
		t.Fatal(err)
	}
	svc2, err := NewService(ServiceConfig{Paths: paths, Config: cfg2})
	if err != nil {
		t.Fatal(err)
	}

	edit1 := config.RouterCredentials{APIKey: "rotated-key", ClusterToken: "initial-token"}
	edit2 := config.RouterCredentials{APIKey: "initial-key", ClusterToken: "rotated-token"}

	start := make(chan struct{})
	errs := make([]error, 2)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		<-start
		errs[0] = svc1.saveRouterSettings(cfg1, initial, edit1)
	}()
	go func() {
		defer wg.Done()
		<-start
		errs[1] = svc2.saveRouterSettings(cfg2, initial, edit2)
	}()
	close(start)
	wg.Wait()

	var okCount, staleCount int
	var winner config.RouterCredentials
	for i, err := range errs {
		if err == nil {
			okCount++
			if i == 0 {
				winner = edit1
			} else {
				winner = edit2
			}
		} else if strings.Contains(err.Error(), "credentials.toml changed") {
			staleCount++
		} else {
			t.Fatalf("unexpected error from goroutine %d: %v", i, err)
		}
	}
	if okCount != 1 || staleCount != 1 {
		t.Fatalf("expected 1 success + 1 stale conflict, got ok=%d stale=%d errs=%v", okCount, staleCount, errs)
	}
	onDisk, err := paths.LoadCredentials()
	if err != nil {
		t.Fatal(err)
	}
	if onDisk != winner {
		t.Fatalf("on-disk credentials = %+v, want winner %+v", onDisk, winner)
	}
}

func TestClusterFormsPreserveIndependentMasterSettings(t *testing.T) {
	for _, prefix := range []bool{false, true} {
		m := newTestModel(t, TabConfig)
		cfg := m.svc.GetConfig()
		cfg.Cluster = config.ClusterConfig{Role: config.ClusterRoleMaster, PrefixWorkerModels: prefix, ReplicateOnBusy: !prefix}
		if err := m.svc.SaveConfig(&cfg); err != nil {
			t.Fatal(err)
		}
		for _, tab := range []Tab{TabConfig, TabDashboard} {
			m.tab = tab
			if tab == TabConfig {
				m.Update(key('C'))
			} else {
				m.Update(key('S'))
			}
			f := m.modal.(*formModal)
			if f.findField("cluster.prefix_worker_models").value != prefix || f.findField("cluster.replicate_on_busy").value != !prefix {
				t.Fatalf("tab %v changed master settings %+v", tab, cfg.Cluster)
			}
			m.modal = nil
		}
	}
}

func TestDashboardClusterConfigReloadsOnOpen(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.server.Running = true
	m.Update(key('c'))
	if !m.dash.cluster {
		t.Fatal("expected cluster monitor")
	}
	cfg := m.svc.GetConfig()
	cfg.Cluster = config.ClusterConfig{Role: config.ClusterRoleMesh, MeshPeers: "http://peer:8080", PrefixWorkerModels: true}
	cfg.Router.MaxLoaded = 2
	path := m.svc.Paths().ConfigFile()
	// Simulate a config change outside the running TUI.
	if err := config.SaveConfig(path, &cfg); err != nil {
		t.Fatal(err)
	}
	m.Update(key('C'))
	f := m.modal.(*formModal)
	role := f.findField("cluster.role")
	if role.options[role.idx] != "mesh" || f.findField("cluster.mesh_peers").text() != cfg.Cluster.MeshPeers ||
		!f.findField("cluster.prefix_worker_models").value || f.findField("router.max_loaded").text() != "2" {
		t.Fatal("dashboard editor did not load the external mesh settings")
	}

	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if err := os.WriteFile(path, []byte("[cluster]\nrole = \"invalid\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m.Update(key('C'))
	if m.modal != nil || !m.statusIsErr {
		t.Fatal("invalid config should report an error instead of opening stale settings")
	}
}

func TestStoppedServeFormReloadsOnOpen(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	cfg := m.svc.GetConfig()
	cfg.Cluster = config.ClusterConfig{Role: config.ClusterRoleMesh, MeshPeers: "http://peer:8080", ReplicateOnBusy: true}
	path := m.svc.Paths().ConfigFile()
	if err := config.SaveConfig(path, &cfg); err != nil {
		t.Fatal(err)
	}
	m.Update(key('S'))
	f := m.modal.(*formModal)
	role := f.findField("cluster.role")
	if role.options[role.idx] != "mesh" || f.findField("cluster.mesh_peers").text() != cfg.Cluster.MeshPeers ||
		!f.findField("cluster.replicate_on_busy").value {
		t.Fatal("stopped serve form did not reload saved settings")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if err := os.WriteFile(path, []byte("[cluster]\nrole = \"invalid\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m.Update(key('S'))
	if m.modal != nil || !m.statusIsErr {
		t.Fatal("invalid config opened a stale serve form")
	}
}

func TestMeshSettingsForm(t *testing.T) {
	const peers = "http://127.0.0.1:9010,http://127.0.0.1:9011"
	m := newTestModel(t, TabConfig)
	m.Update(key('C'))
	f := m.modal.(*formModal)
	role := f.findField("cluster.role")
	role.idx = 3
	if view := f.view(120, 40); !strings.Contains(view, "comma-separated URLs in cluster.mesh_peers") {
		t.Fatal(view)
	}
	f.findField("cluster.prefix_worker_models").value = true
	f.findField("cluster.replicate_on_busy").value = true
	field := f.findField("cluster.mesh_peers")
	field.input.SetValue(peers + ",")
	if _, closed := f.submitForm(m); closed {
		t.Fatal("invalid mesh peer saved")
	}
	field.input.SetValue(peers)
	if _, closed := f.submitForm(m); !closed {
		t.Fatal("valid mesh rejected")
	}
	if err := m.svc.ReloadConfig(); err != nil {
		t.Fatal(err)
	}
	got := m.svc.GetConfig().Cluster
	if args := strings.Join(detachedClusterArgs(&got), " "); args != "--mesh "+peers+" --prefix-worker-models=true --replicate-on-busy=true" {
		t.Fatal(args)
	}
	if got.Role != config.ClusterRoleMesh || got.MeshPeers != peers || !got.PrefixWorkerModels || !got.ReplicateOnBusy {
		t.Fatal(got)
	}
}

func TestDashboardClusterGrid(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 121, 40
	m.server.Running = true
	m.server.Metrics.Cluster = &router.ClusterStatus{
		Role: "master",
		Nodes: []router.ClusterNode{
			{Address: "local", MaxLoaded: 2},
			{Address: "gpu01", AgeSeconds: 12, Occupied: 2, MaxLoaded: 3, Active: 1},
		},
	}
	m.activity = []string{"activity marker"}
	m.instances = make([]InstanceInfo, 30)
	m.instances[29].ModelLabel = "selected-model"
	m.dash.cursor = 29
	view := ansiSGR.ReplaceAllString(m.viewDashboard(), "")
	lines := strings.Split(view, "\n")
	top, activity := m.dashboardLayoutBudget()
	if len(lines) != top+activity || activity != 8 || !strings.Contains(lines[top+1], "Activity") || !strings.Contains(lines[top+2], "activity marker") {
		t.Fatalf("activity moved:\n%s", view)
	}
	geom := m.dashboardTableGeom()
	divider := geom.maxRows + 4
	for y, titles := range map[int][2]string{1: {"Router Server", "Instances (ps)"}, divider + 1: {"Cluster", "Instance Details"}} {
		if !strings.Contains(lines[y], titles[0]) || strings.Index(lines[y], titles[1]) <= strings.Index(lines[y], titles[0]) {
			t.Fatalf("misaligned panes:\n%s", view)
		}
	}
	for _, want := range []string{"master · 2 nodes", "gpu01", "12s ago", "2/3", "model:    selected-model"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q:\n%s", want, view)
		}
	}
	m = updateMouse(t, m, mousePress(m.width-10, divider+5))
	if m.dash.cursor != 29 {
		t.Fatal("click in details changed the instance selection")
	}
	m = updateMouse(t, m, mousePress(10, divider+5))
	m = updateMouse(t, m, mousePress(m.width-10, geom.firstRowY+geom.maxRows))
	if m.dash.cursor != 29 {
		t.Fatal("click outside the table changed selection")
	}
	m = updateMouse(t, m, mousePress(m.width-10, geom.firstRowY))
	if m.dash.cursor != len(m.instances)-geom.maxRows {
		t.Fatal("scrolled instance click missed the first visible row")
	}
}

func TestDashboardClusterStates(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 96, 24
	check := func(want string) {
		t.Helper()
		if view := m.viewDashboard(); !strings.Contains(view, want) {
			t.Fatalf("missing %q:\n%s", want, view)
		}
	}
	check("Router stopped")
	m.server.Running = true
	check("Standalone")
	c := &router.ClusterStatus{Role: "worker", Master: "http://master:8080"}
	m.server.Metrics.Cluster = c
	check("worker · retrying")
	c.Registered = true
	check("worker · registered")
	m.server.MetricsUnavailable = true
	check("Metrics unavailable")
	if strings.Contains(m.viewDashboard(), "registered") {
		t.Fatal("displayed stale registration")
	}
}

func TestDashboardShortGridPreservesActivity(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width = 100
	for _, height := range []int{12, 18, 19, 20} {
		m.height = height
		m.instances = []InstanceInfo{{InstanceID: "alpha"}, {InstanceID: "beta"}}
		m.dash.cursor = 1
		top, activity := m.dashboardLayoutBudget()
		lines := strings.Split(m.viewDashboard(), "\n")
		if len(lines) != top+activity || !strings.Contains(lines[top+1], "Activity") {
			t.Fatal("short grid displaced Activity")
		}
		geom := m.dashboardTableGeom()
		if y := selectedRowY(t, m.View(), "beta"); y != geom.firstRowY+min(1, geom.maxRows-1) {
			t.Fatalf("short grid selection rendered at %d", y)
		}
	}
}

func TestDashboardCompactCluster(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.server.Running = true
	c := &router.ClusterStatus{Role: "mesh", Nodes: []router.ClusterNode{
		{Address: "local", Occupied: 1, MaxLoaded: 2}, {Address: "gpu", MaxLoaded: 3, Active: 2, Queued: 1}, {Address: "remote", MaxLoaded: 1},
	}}
	m.server.Metrics.Cluster = c
	for h, want := range map[int]string{1: "mesh · 3 nodes", 2: "1/6 slots · 2 active · 1 queued", 3: "1/6 slots", 4: "2 of 3 nodes", 5: "remote"} {
		if got := m.dashboardClusterStatus(44, h); !strings.Contains(got, want) || strings.Count(got, "\n") >= h {
			t.Errorf("height %d: %q, want %q", h, got, want)
		}
	}
	c.Nodes = c.Nodes[:1]
	if got := m.dashboardClusterStatus(44, 3); !strings.Contains(got, "local") {
		t.Fatal(got)
	}
	m.width, m.height = 95, 30
	if view := m.viewDashboard(); strings.Contains(view, "c expand") || !strings.Contains(view, "mesh · 1 node") {
		t.Fatal(view)
	}
	m.server.MetricsUnavailable = true
	if strings.Contains(m.viewDashboard(), "mesh · 1 node") {
		t.Fatal("stale narrow summary")
	}
}

func TestDashboardGridRefreshAndMonitor(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 120, 32
	if _, cmd := m.Update(key('r')); cmd == nil || !m.detachedRefreshing {
		t.Fatal("refresh skipped")
	}
	m.Update(key('c'))
	if !m.dash.cluster {
		t.Fatal("monitor did not open")
	}
	m.Update(key('c'))
	if !strings.Contains(m.viewDashboard(), "Cluster · c expand") {
		t.Fatal("grid did not return")
	}
}

func TestClusterDirectRunVisibility(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 110, 30
	m.server.Running = true
	m.server.Metrics.Cluster = &router.ClusterStatus{
		Role: "mesh", Nodes: []router.ClusterNode{{Address: "local", MaxLoaded: 1}, {Address: "peer", MaxLoaded: 1}},
		Models: []router.ClusterModel{{ID: "vision", Status: router.StatusUnloaded, Providers: []string{"local"}}},
	}
	m.Update(instancesMsg{instances: []InstanceInfo{
		{Source: "tui-run", InstanceID: "session-1", ModelLabel: "vision", State: "ready", Managed: true},
		{Source: "tui-run", ModelLabel: "leaving", State: "stopping"},
		{Source: "external", ModelLabel: "other", State: "ready"},
	}})
	m.Update(key('c'))
	if view := m.View(); !strings.Contains(view, "direct: vision") || !strings.Contains(view, "0/1 slots") {
		t.Errorf("missing direct run in ready models:\n%s", view)
	}
	m.Update(key('j'))
	if selection := m.clusterSelection(); !strings.Contains(selection, "peer") || strings.Contains(selection, "vision") {
		t.Errorf("direct run leaked into peer details: %s", selection)
	}
	m.Update(key('v'))
	if view := m.View(); m.clusterRowCount() != 2 || !strings.Contains(view, "local (direct)") || !strings.Contains(view, "session-1") || !strings.Contains(view, "unloaded") {
		t.Errorf("missing separate direct and router states:\n%s", view)
	}
	m.Update(key('j'))
	if selection := m.clusterSelection(); !strings.Contains(selection, "vision · unloaded") {
		t.Errorf("wrong catalog selection: %s", selection)
	}
	m.Update(instancesMsg{})
	if m.dash.clusterCursor != 0 {
		t.Errorf("cursor remained past the final model after exit: %d", m.dash.clusterCursor)
	}
	if view := m.View(); m.clusterRowCount() != 1 || strings.Contains(view, "direct") {
		t.Errorf("direct run remained after exit:\n%s", view)
	}
}
