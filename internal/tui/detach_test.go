package tui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

const fakeHelperEnv = "LLMMGR_TUI_FAKE_HELPER"

// TestMain lets the compiled test binary double as a hermetic fake `llmmgr`
// subprocess when LLMMGR_TUI_FAKE_HELPER=1 is set in the child's
// environment — zero external shell/env dependencies, works hermetically
// inside the Nix sandbox and on both Linux and macOS.
func TestMain(m *testing.M) {
	if os.Getenv(fakeHelperEnv) == "1" && len(os.Args) >= 2 {
		switch os.Args[1] {
		case "serve":
			os.Exit(runFakeServeHelper(os.Args[2:]))
		case "run":
			os.Exit(runFakeRunHelper(os.Args[2:]))
		}
	}
	os.Exit(m.Run())
}

// runFakeServeHelper mimics `llmmgr serve`: verifies --api-key never leaks
// onto argv, binds loopback, serves /healthz + /v1/models + /metrics,
// increments CatalogReloadsTotal on SIGHUP and exits cleanly on SIGTERM.
func runFakeServeHelper(args []string) int {
	for _, a := range args {
		if a == "--api-key" || strings.HasPrefix(a, "--api-key=") {
			_, _ = fmt.Fprintln(os.Stderr, "security violation: --api-key passed in argv")
			return 3
		}
	}
	key := os.Getenv("LLMMGR_API_KEY")
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "listen: %v\n", err)
		return 1
	}
	var reloads, rejections atomic.Uint64
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	checkAuth := func(w http.ResponseWriter, r *http.Request) bool {
		if key != "" && r.Header.Get("Authorization") != "Bearer "+key {
			w.WriteHeader(http.StatusUnauthorized)
			return false
		}
		return true
	}
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"demo-model"}]}`))
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(w, r) {
			return
		}
		count := reloads.Load()
		snap := router.MetricsSnapshot{
			CatalogModelsTotal:         2,
			CatalogModelsProvisioned:   1,
			CatalogReloadsTotal:        count,
			CatalogReloadFailuresTotal: rejections.Load(),
			MaxLoaded:                  1,
		}
		if count > 0 {
			snap.CatalogModelsProvisioned = 2
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(snap)
	})
	srv := &http.Server{Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() { _ = srv.Serve(ln) }()

	hupCh := make(chan os.Signal, 4)
	signal.Notify(hupCh, syscall.SIGHUP)
	go func() {
		for range hupCh {
			if reloads.Load() > 0 {
				rejections.Add(1)
				continue
			}
			// Keep serving old counts during a slow hardware probe.
			time.Sleep(400 * time.Millisecond)
			reloads.Add(1)
		}
	}()

	_, _ = fmt.Fprintf(os.Stdout, "llmmgr: serving 2 catalog model(s) (1 provisioned) on http://%s\n", ln.Addr().String())
	_ = os.Stdout.Sync()

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	<-sigCh
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
	return 0
}

// runFakeRunHelper mimics `llmmgr run`: binds an ephemeral port, prints the
// standard startup summary lines, and exits cleanly on SIGTERM.
func runFakeRunHelper(args []string) int {
	ref := "demo-model"
	if len(args) > 0 {
		ref = args[0]
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "listen: %v\n", err)
		return 1
	}
	defer func() { _ = ln.Close() }()

	_, _ = fmt.Fprintf(os.Stdout, "llmmgr: serving %s\n", ref)
	_, _ = fmt.Fprintf(os.Stdout, "  endpoint: http://%s\n", ln.Addr().String())
	_, _ = fmt.Fprintf(os.Stdout, "  instance: fake-inst-%d\n", os.Getpid())
	_, _ = fmt.Fprintf(os.Stdout, "  pid:      %d\n", os.Getpid())
	_, _ = fmt.Fprintf(os.Stdout, "  engine:   llama.cpp prebuilt-cpu b13494 (prebuilt-upstream, prebuilt-upstream)\n")
	_ = os.Stdout.Sync()

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	<-sigCh
	return 0
}

func TestSessionsReconcilePrunesDeadAndRecycledPIDs(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	selfPID := os.Getpid()
	selfStart, err := store.ReadProcStartTime(selfPID)
	if err != nil {
		t.Fatalf("ReadProcStartTime(self): %v", err)
	}

	live := DetachedSession{
		ID:            "serve-live",
		Kind:          SessionKindServe,
		PID:           selfPID,
		ProcStartTime: selfStart,
		Address:       "127.0.0.1:18080",
		LogID:         "serve-live",
		StartedAt:     nowRFC3339(),
	}
	dead := DetachedSession{
		ID:            "run-dead",
		Kind:          SessionKindRun,
		PID:           1 << 30, // impossible PID
		ProcStartTime: 99999,
		Address:       "http://127.0.0.1:19999",
		LogID:         "run-dead",
		StartedAt:     nowRFC3339(),
	}
	recycled := DetachedSession{
		ID:            "run-recycled",
		Kind:          SessionKindRun,
		PID:           selfPID,
		ProcStartTime: selfStart + 777, // mismatched start identity
		Address:       "http://127.0.0.1:19998",
		LogID:         "run-recycled",
		StartedAt:     nowRFC3339(),
	}

	if err := writeSessionsDocLocked(sessionsFilePath(paths), sessionsDoc{
		Schema:   sessionFileSchema,
		Sessions: []DetachedSession{live, dead, recycled},
	}); err != nil {
		t.Fatalf("seed sessions file: %v", err)
	}

	got, err := ReconcileSessions(paths)
	if err != nil {
		t.Fatalf("ReconcileSessions: %v", err)
	}
	if len(got) != 1 || got[0].ID != "serve-live" {
		t.Fatalf("reconciled sessions = %+v, want only serve-live", got)
	}

	// File on disk must have pruned dead & recycled entries.
	raw, err := os.ReadFile(sessionsFilePath(paths))
	if err != nil {
		t.Fatalf("read reconciled file: %v", err)
	}
	if strings.Contains(string(raw), "run-dead") || strings.Contains(string(raw), "run-recycled") {
		t.Errorf("pruned sessions remained on disk:\n%s", string(raw))
	}
}

func TestDetachedHealthAndProbesUseLoopbackAndReuseConnections(t *testing.T) {
	var connections atomic.Int32
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Host, "127.0.0.1:") {
			t.Errorf("unexpected probe host %q", r.Host)
		}
		if r.URL.Path == "/v1/models" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		_, _ = fmt.Fprintln(w, "ok")
	}))
	server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			connections.Add(1)
		}
	}
	server.Start()
	defer server.Close()
	addr := strings.Replace(server.Listener.Addr().String(), "127.0.0.1", "0.0.0.0", 1)
	logPath := t.TempDir() + "/serve.log"
	if err := os.WriteFile(logPath, []byte("llmmgr: serving 0 catalog model(s) (0 provisioned) on http://"+addr+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if got, err := waitDetachedServeReady(ctx, logPath, "0.0.0.0", 0, nil); err != nil || got != addr {
		t.Fatalf("bound address = %q, %v", got, err)
	}
	_, rt := newTestRuntime(t)
	rt.detachedServer = &DetachedSession{Address: addr}
	rt.serverRunning = true
	for _, path := range []string{"/healthz", "/v1/models", "/healthz"} {
		if _, err := rt.ProbeServer(ctx, path); err != nil {
			t.Fatal(err)
		}
	}
	if got := connections.Load(); got != 1 {
		t.Errorf("startup and three probes opened %d connections", got)
	}
}

func TestDetachedBackgroundPollSkipsTopologyAndDashboardCatchesUp(t *testing.T) {
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	var summaries, full atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		snap := router.MetricsSnapshot{MaxLoaded: 2, CatalogModelsTotal: 8}
		if r.URL.Query().Get("cluster") == "1" {
			full.Add(1)
			snap.Cluster = &router.ClusterStatus{Role: "mesh"}
		} else {
			summaries.Add(1)
		}
		_ = json.NewEncoder(w).Encode(snap)
	}))
	defer server.Close()
	m := newTestModel(t, TabModels)
	m.rt.detachedServer = &DetachedSession{ID: "live", PID: os.Getpid(), ProcStartTime: start, Address: server.Listener.Addr().String()}
	m.rt.serverRunning = true
	m.rt.detachedMetrics.Cluster = &router.ClusterStatus{Role: "worker"}
	drainTUICmds(t, m, m.refreshDetachedCmd())
	if summaries.Load() != 1 || full.Load() != 0 || m.server.TotalCatalogCount != 8 ||
		m.server.Metrics.Cluster == nil || m.server.Metrics.Cluster.Role != "worker" {
		t.Fatalf("summary lost dashboard state or fetched topology: %+v", m.server)
	}
	// The user changes tabs before the existing poll's completion arrives.
	poll := m.refreshDetachedCmd()
	m.tab = TabDashboard
	if m.refreshDetachedCmd() != nil {
		t.Fatal("overlapping poll")
	}
	drainTUICmds(t, m, poll)
	if summaries.Load() != 2 || full.Load() != 1 || m.server.Metrics.Cluster == nil || m.server.Metrics.Cluster.Role != "mesh" {
		t.Fatalf("dashboard did not immediately refresh topology: %+v", m.server)
	}
}

func TestDetachedTopologyUnknownAfterSummaryRecovery(t *testing.T) {
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	var healthy atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !healthy.Load() {
			http.Error(w, "offline", http.StatusServiceUnavailable)
			return
		}
		_ = json.NewEncoder(w).Encode(router.MetricsSnapshot{MaxLoaded: 2})
	}))
	defer server.Close()
	m := newTestModel(t, TabDashboard)
	rt := m.rt
	rt.serverRunning = true
	rt.detachedServer = &DetachedSession{ID: "live", PID: os.Getpid(), ProcStartTime: start, Address: server.Listener.Addr().String()}
	rt.detachedMetrics.Cluster = &router.ClusterStatus{Role: "mesh"}
	rt.RefreshDetached(t.Context())
	if st := rt.ServerStatus(); !st.MetricsUnavailable || st.Metrics.Cluster != nil {
		t.Fatalf("failed poll kept stale topology: %+v", st)
	}
	healthy.Store(true)
	rt.refreshDetached(t.Context(), false)
	m.server = rt.ServerStatus()
	if m.server.MetricsUnavailable || m.server.Metrics.MaxLoaded != 2 {
		t.Fatal("summary did not restore counters")
	}
	for _, view := range []string{m.dashboardClusterStatus(80, 3), m.viewCluster()} {
		if !strings.Contains(view, "Loading cluster") || strings.Contains(view, "Standalone") || strings.Contains(view, "No cluster reported") {
			t.Errorf("missing pending state after summary recovery: %s", view)
		}
	}
	rt.RefreshDetached(t.Context())
	m.server = rt.ServerStatus()
	if !strings.Contains(m.dashboardClusterStatus(80, 3), "Standalone") || !strings.Contains(m.viewCluster(), "No cluster reported") {
		t.Fatal("full poll did not confirm standalone router")
	}
}

func TestDelayedReattachCannotUndoStartAndStop(t *testing.T) {
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	entered, release := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		<-release
		_ = json.NewEncoder(w).Encode(router.MetricsSnapshot{MaxLoaded: 1})
	}))
	defer server.Close()
	svc, rt := newTestRuntime(t)
	sess := DetachedSession{ID: "old", Kind: SessionKindServe, PID: os.Getpid(), ProcStartTime: start, Address: server.Listener.Addr().String()}
	if err := UpsertSession(svc.Paths(), sess); err != nil {
		t.Fatal(err)
	}
	done := make(chan ReattachSummary, 1)
	go func() { done <- rt.Reattach(t.Context()) }()
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		close(release)
		t.Fatal("reattach did not probe the recorded session")
	}
	// The earlier poll is still reading metrics when a separate lifetime
	// of a router begins and ends.
	zero := 0
	if err := rt.StartServer(t.Context(), ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
		close(release)
		t.Fatal(err)
	}
	if err := rt.StopServer(t.Context()); err != nil {
		close(release)
		t.Fatal(err)
	}
	close(release)
	if summary := <-done; summary.Server != nil || rt.ServerStatus().Running {
		t.Fatal("a stale attach overwrote a newer stop")
	}
}

func TestDetachedPollCannotUndoReload(t *testing.T) {
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		old  router.MetricsSnapshot
	}{
		{"successful reload", router.MetricsSnapshot{CatalogReloadsTotal: 1, CatalogReloadFailuresTotal: 1}},
		{"rejected reload", router.MetricsSnapshot{CatalogReloadsTotal: 2}},
		{"completed verification", router.MetricsSnapshot{CatalogReloadsTotal: 2, CatalogReloadFailuresTotal: 1, CatalogModelsVerifying: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newTestModel(t, TabCatalog)
			started, release := make(chan struct{}), make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				close(started)
				<-release
				_ = json.NewEncoder(w).Encode(tc.old)
			}))
			defer server.Close()
			rt := m.rt
			rt.detachedServer = &DetachedSession{ID: "live", PID: os.Getpid(), ProcStartTime: start, Address: server.Listener.Addr().String()}
			rt.serverRunning = true
			done := make(chan struct{})
			go func() { rt.RefreshDetached(t.Context()); close(done) }()
			<-started
			// Publish a newer result while the old HTTP reply is held.
			rt.mu.Lock()
			rt.detachedMetrics = router.MetricsSnapshot{CatalogReloadsTotal: 2, CatalogReloadFailuresTotal: 1,
				CatalogModelsTotal: 3, CatalogModelsProvisioned: 2, MaxLoaded: 1}
			rt.provisionedCount, rt.catalogCount = 2, 3
			rt.mu.Unlock()
			close(release)
			<-done
			st := rt.ServerStatus()
			if st.Metrics.CatalogReloadsTotal != 2 || st.Metrics.CatalogReloadFailuresTotal != 1 ||
				st.Metrics.CatalogModelsVerifying != 0 || st.ProvisionedCount != 2 || st.TotalCatalogCount != 3 {
				t.Fatalf("stale poll overwrote confirmed metrics: %+v", st)
			}
		})
	}
}

func TestDetachedExternalReloadRefreshesOpenCatalogOnce(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.rt.detachedServer = &DetachedSession{ID: "live", Address: "127.0.0.1:8765"}
	m.rt.serverRunning = true
	m.refreshServerStatus()
	m.rt.detachedMetrics.CatalogReloadsTotal++
	_, cmd := m.Update(detachedRefreshedMsg{})
	if cmd == nil {
		t.Fatal("missed an external or late reload with unchanged counts")
	}
	drainTUICmds(t, m, cmd)
	if _, next := m.Update(detachedRefreshedMsg{}); next != nil || !m.catalog.loaded {
		t.Fatal("unchanged poll should reuse the refreshed catalog")
	}
	m.rt.detachedMetrics.CatalogReloadFailuresTotal++
	if _, next := m.Update(detachedRefreshedMsg{}); next != nil || !m.statusIsErr || !strings.Contains(m.statusMsg, "reload failed") {
		t.Fatal("external rejection should be visible without replacing catalog rows")
	}
}

func TestLateCatalogReloadStatus(t *testing.T) {
	for _, outcome := range []string{"success", "rejected", "new status", "poll before callback"} {
		t.Run(outcome, func(t *testing.T) {
			m := newTestModel(t, TabCatalog)
			m.rt.detachedServer = &DetachedSession{ID: "live", Address: "127.0.0.1:8765"}
			m.rt.serverRunning = true
			before := router.MetricsSnapshot{CatalogReloadsTotal: 3, CatalogReloadFailuresTotal: 2}
			m.rt.detachedMetrics = before
			m.refreshServerStatus()
			// Deliver the real timeout error after the signal was sent.
			ctx, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
			defer cancel()
			_, err := waitForCatalogReload(ctx, *m.rt.detachedServer, "", before)
			cmd := m.reloadServerCatalog()
			m.jobs.CancelAll()
			msg := cmd().(jobResult)
			msg.Err = err
			if outcome == "poll before callback" {
				m.rt.detachedMetrics.CatalogReloadsTotal++
				m.Update(detachedRefreshedMsg{})
			}
			_, next := m.Update(msg)
			if outcome != "poll before callback" {
				if !strings.Contains(m.statusMsg, "unconfirmed") || strings.Contains(m.statusMsg, "failed") ||
					strings.Contains(strings.Join(m.activity, "\n"), "failed") {
					t.Fatalf("reported a rejection before the outcome was known: %q %v", m.statusMsg, m.activity)
				}
				if outcome == "new status" {
					m.setStatusErr("download failed")
				}
				if outcome == "rejected" {
					m.rt.detachedMetrics.CatalogReloadFailuresTotal++
				} else {
					m.rt.detachedMetrics.CatalogReloadsTotal++
				}
				_, next = m.Update(detachedRefreshedMsg{})
			}
			drainTUICmds(t, m, next)
			switch outcome {
			case "rejected":
				if !m.statusIsErr || !strings.Contains(m.statusMsg, "reload failed") {
					t.Fatalf("missed late rejection: %q", m.statusMsg)
				}
			case "new status":
				if m.statusMsg != "download failed" {
					t.Fatalf("late success erased an unrelated error: %q", m.statusMsg)
				}
			default:
				if !m.catalog.loaded || m.statusIsErr || !strings.Contains(m.statusMsg, "catalog reloaded") {
					t.Fatalf("missed late confirmation: %q, loaded %t", m.statusMsg, m.catalog.loaded)
				}
			}
		})
	}
}

func TestDetachedEngineRefreshWaitsForReloadAndRecoversHardware(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(fakeHelperEnv, "1")
	m.svc.cfg.SelfBinary = exe
	zero := 0
	ctx := t.Context()
	if err := m.rt.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = m.rt.StopServer(ctx) }()
	m.refreshServerStatus()
	seedLocalModelSet(t, m, "org", "repo", strings.Repeat("a", 40), "q4_k_m", "", false, nil)
	if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{ID: "chat", HFRef: "hf:org/repo", Quant: "q4_k_m", EnginePolicy: "auto", RouterExposed: true}); err != nil {
		t.Fatal(err)
	}
	runner := &recoveringBadgeRunner{}
	m.svc.prober = &hwdetect.Prober{ReadFile: os.ReadFile, Runner: runner}
	m.Update(m.loadHardware()())
	m.setStatus("Switched engine")
	reload := m.refreshCatalogAndRouter()
	if m.catalog.duringRefresh != nil {
		t.Fatal("started catalog preview before reload confirmation")
	}
	// A tick between publication and job completion must not start a
	// second preview or consume the confirmation.
	result := reload()
	if _, cmd := m.Update(detachedRefreshedMsg{}); cmd != nil {
		t.Fatal("poll raced the local reload callback")
	}
	_, cmd := m.Update(result)
	drainTUICmds(t, m, cmd)
	if m.statusIsErr || !strings.Contains(m.statusMsg, "server catalog reloaded") ||
		m.server.Metrics.CatalogReloadsTotal != 1 || !m.catalog.loaded ||
		runner.calls != 2 || acceleratorLabel(m.hw) != "Recovered GPU" {
		t.Fatalf("after update: %q, reloads %d, loaded %t, calls %d, badge %q", m.statusMsg, m.server.Metrics.CatalogReloadsTotal, m.catalog.loaded, runner.calls, acceleratorLabel(m.hw))
	}
	m.catalog.loaded = false
	drainTUICmds(t, m, m.refreshCatalogAndRouter())
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "reload failed") || !m.catalog.loaded {
		t.Fatalf("rejected reload lost error or hid local edit: %q, loaded %t", m.statusMsg, m.catalog.loaded)
	}
}

func TestDetachedServerLifecycleReattachReloadAndStop(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	const secretKey = "detach-test-bearer-secret-98765"
	t.Setenv(fakeHelperEnv, "1")
	t.Setenv("LLMMGR_API_KEY", secretKey)

	paths := config.PathsFromRoot(t.TempDir())
	svc, err := NewService(ServiceConfig{Paths: paths, SelfBinary: exe})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	rt1 := NewRuntimeManager(svc)
	rt1.lastLoadFailures = 7
	ctx := context.Background()

	zero := 0
	if err := rt1.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &zero, APIKey: secretKey}); err != nil {
		t.Fatalf("StartServer(detached): %v", err)
	}
	// Safety cleanup in case an assertion fails below.
	defer func() {
		_ = rt1.StopServer(context.Background())
	}()

	st1 := rt1.ServerStatus()
	rt1.mu.Lock()
	initialFailures := rt1.lastLoadFailures
	rt1.lastLoadFailures = 5 // Simulate failures seen by the first TUI.
	rt1.mu.Unlock()
	if initialFailures != st1.Metrics.LoadFailuresTotal {
		t.Errorf("startup retained %d failures from another session", initialFailures)
	}
	if !st1.Running || !st1.AuthEnabled {
		t.Fatalf("st1 = %+v, want Running=true AuthEnabled=true", st1)
	}
	if !rt1.CanDetach() {
		t.Fatal("CanDetach() = false for detached server")
	}

	// Session file must exist AND never contain the bearer key.
	raw, err := os.ReadFile(sessionsFilePath(paths))
	if err != nil {
		t.Fatalf("read tui-sessions.json: %v", err)
	}
	if strings.Contains(string(raw), secretKey) {
		t.Fatal("tui-sessions.json leaked the bearer API key!")
	}

	// Simulate detach: drop rt1 WITHOUT stopping, launch a brand-new rt2
	// and verify automatic Reattach + live metrics + SIGHUP reload + stop.
	rt2 := NewRuntimeManager(svc)
	summary := rt2.Reattach(ctx)
	if summary.Server == nil {
		t.Fatalf("rt2.Reattach() found no server (summary=%+v)", summary)
	}
	if !rt2.ServerStatus().Running || rt2.ServerStatus().Address != st1.Address {
		t.Fatalf("rt2.ServerStatus = %+v, want running at %s", rt2.ServerStatus(), st1.Address)
	}
	if !rt2.CanDetach() {
		t.Error("rt2.CanDetach() = false after reattach")
	}

	// SIGHUP catalog reload must reach the detached process.
	total, prov, err := rt2.ReloadServerCatalog(ctx)
	if err != nil {
		t.Fatalf("rt2.ReloadServerCatalog: %v", err)
	}
	if total != 2 || prov != 2 {
		t.Errorf("reload counts = %d/%d, want 2/2", total, prov)
	}
	rt2.RefreshDetached(ctx)
	if got := rt2.ServerStatus().Metrics.CatalogReloadsTotal; got < 1 {
		t.Errorf("CatalogReloadsTotal after SIGHUP = %d, want >= 1", got)
	}
	if _, _, err := rt2.ReloadServerCatalog(ctx); err == nil || !strings.Contains(err.Error(), "reload failed") {
		t.Fatalf("rejected reload did not report failure: %v", err)
	}
	short, cancel := context.WithTimeout(ctx, 250*time.Millisecond)
	defer cancel()
	if _, err := waitForCatalogReload(short, *summary.Server, secretKey, router.MetricsSnapshot{
		CatalogReloadsTotal: 1, CatalogReloadFailuresTotal: 1,
	}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("unchanged counters should time out: %v", err)
	}
	// Without access to metrics a local catalog scan cannot establish
	// whether the detached process accepted the new configuration.
	if _, _, err := rt2.reloadDetachedServer(ctx, *summary.Server, "unavailable-key"); err == nil ||
		!strings.Contains(err.Error(), "unconfirmed") || strings.Contains(err.Error(), "unavailable-key") {
		t.Fatalf("reload without metrics access: %v", err)
	}

	// Authenticated /v1/models probe works on the reattached server.
	probe, err := rt2.ProbeServer(ctx, "/v1/models")
	if err != nil || !strings.Contains(probe, "HTTP 200") || !strings.Contains(probe, "demo-model") {
		t.Errorf("rt2.ProbeServer(/v1/models) = %q, %v", probe, err)
	}

	// Clean stop from the reattached manager terminates the server and
	// clears tui-sessions.json.
	stopping, release := make(chan struct{}), make(chan struct{})
	rt2.stopWorker = func() { close(stopping); <-release }
	stopped := make(chan error, 1)
	go func() { stopped <- rt2.StopServer(ctx) }()
	<-stopping
	rt2.RefreshDetached(ctx)
	if rt2.ServerStatus().Running || rt2.Reattach(ctx).Server != nil {
		t.Error("dashboard reattached a stopping server")
	}
	if sessions, err := ReconcileSessions(paths); err != nil || len(sessions) != 0 {
		t.Errorf("stopping server still discoverable: %+v, %v", sessions, err)
	}
	if err := rt2.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &zero}); !errors.Is(err, errServerTransition) {
		t.Errorf("start during shutdown: %v", err)
	}
	close(release)
	if err := <-stopped; err != nil {
		t.Fatalf("rt2.StopServer: %v", err)
	}
	for deadline := time.Now().Add(3 * time.Second); rt1.ServerStatus().Running && time.Now().Before(deadline); {
		time.Sleep(10 * time.Millisecond)
	}
	rt1.mu.Lock()
	remainingFailures := rt1.lastLoadFailures
	rt1.mu.Unlock()
	if remainingFailures != 0 {
		t.Errorf("exit watcher retained %d failures", remainingFailures)
	}
	if rt2.ServerStatus().Running {
		t.Error("rt2 still reports running after StopServer")
	}
	remaining, err := ReconcileSessions(paths)
	if err != nil {
		t.Fatalf("ReconcileSessions after stop: %v", err)
	}
	if len(remaining) != 0 {
		t.Errorf("remaining sessions after stop = %+v, want empty", remaining)
	}
}

func TestDetachedRunLifecycleReattachAndStop(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	t.Setenv(fakeHelperEnv, "1")

	paths := config.PathsFromRoot(t.TempDir())
	svc, err := NewService(ServiceConfig{Paths: paths, SelfBinary: exe})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	rt1 := NewRuntimeManager(svc)
	ctx := context.Background()

	info, err := rt1.StartModelRun(ctx, RunModelOpts{
		Ref:       "hf:demo/tiny:q4_k_m",
		AllowPull: true,
	})
	if err != nil {
		t.Fatalf("StartModelRun(detached): %v", err)
	}
	defer func() {
		_ = rt1.StopInstance(context.Background(), info.InstanceID)
	}()

	if info.PID <= 0 || !strings.HasPrefix(info.Endpoint, "http://127.0.0.1:") {
		t.Fatalf("unexpected detached run info: %+v", info)
	}
	if !rt1.CanDetach() {
		t.Fatal("CanDetach() = false for detached model run")
	}

	// Reattach in a brand-new manager.
	rt2 := NewRuntimeManager(svc)
	summary := rt2.Reattach(ctx)
	if len(summary.Runs) != 1 || summary.Runs[0].ID != info.InstanceID {
		t.Fatalf("rt2.Reattach runs = %+v, want %s", summary.Runs, info.InstanceID)
	}
	found := false
	for _, inst := range rt2.ListInstances(ctx) {
		if inst.InstanceID == info.InstanceID && inst.Source == "tui-run" && inst.Managed {
			found = true
		}
	}
	if !found {
		t.Error("reattached detached run missing from rt2.ListInstances")
	}

	// Stop from the reattached manager.
	if err := rt2.StopInstance(ctx, info.InstanceID); err != nil {
		t.Fatalf("rt2.StopInstance: %v", err)
	}
	remaining, err := ReconcileSessions(paths)
	if err != nil {
		t.Fatalf("ReconcileSessions: %v", err)
	}
	if len(remaining) != 0 {
		t.Errorf("remaining sessions = %+v, want empty", remaining)
	}
}

func TestQuitModalDetachStopCancel(t *testing.T) {
	// With a detached server active, q opens quitModal offering [d], [s], [c].
	m := newTestModel(t, TabDashboard)
	m.rt.mu.Lock()
	m.rt.detachedServer = &DetachedSession{ID: "srv-1", Kind: SessionKindServe, PID: os.Getpid(), Address: "127.0.0.1:8080"}
	m.rt.serverRunning = true
	m.rt.mu.Unlock()

	// Cancel with Esc keeps us in TUI.
	m.requestQuit()
	qm, ok := m.modal.(*quitModal)
	if !ok {
		t.Fatalf("modal = %T, want *quitModal", m.modal)
	}
	if !qm.canDetach {
		t.Fatal("quitModal.canDetach = false for detached server")
	}
	view := m.View()
	if !strings.Contains(view, "Detach & quit") || !strings.Contains(view, "Stop all & quit") {
		t.Errorf("quitModal missing detach/stop options:\n%s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != nil || m.quitting || m.Detached() {
		t.Fatalf("Esc did not cleanly cancel quit: modal=%v quitting=%v detached=%v", m.modal, m.quitting, m.Detached())
	}

	// Pressing 'd' detaches & quits.
	m.requestQuit()
	_, cmd := m.Update(key('d'))
	if cmd == nil || !m.quitting || !m.Detached() {
		t.Fatalf("'d' failed to detach: cmd=%v quitting=%v detached=%v", cmd != nil, m.quitting, m.Detached())
	}

	// Pressing 's' stops all & quits (Detached == false).
	m.quitting = false
	m.detached = false
	m.requestQuit()
	_, cmd = m.Update(key('s'))
	if cmd == nil || !m.quitting || m.Detached() {
		t.Fatalf("'s' failed to stop-all quit: cmd=%v quitting=%v detached=%v", cmd != nil, m.quitting, m.Detached())
	}
}

func TestRefreshDetachedPicksUpExternalCLIServe(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	st, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}

	// Verify detachedChildEnv sets LLMMGR_TUI_MANAGED=1 so TUI-spawned
	// children don't double-register a CLI session.
	env := detachedChildEnv(paths, "", false)
	foundManaged := false
	for _, kv := range env {
		if kv == EnvTUIManaged+"=1" {
			foundManaged = true
			break
		}
	}
	if !foundManaged {
		t.Fatalf("detachedChildEnv did not set %s=1", EnvTUIManaged)
	}

	// Start a RuntimeManager with no running server (simulates an already-open TUI).
	svc, err := NewService(ServiceConfig{Paths: paths})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	rt := NewRuntimeManager(svc)
	if rt.ServerStatus().Running {
		t.Fatal("expected server not running before external serve registers")
	}

	// Simulate an externally started CLI `llmmgr serve` registering itself.
	ext := DetachedSession{
		ID:            "cli-serve-ext",
		Kind:          SessionKindServe,
		PID:           os.Getpid(),
		ProcStartTime: st,
		Address:       "127.0.0.1:18080",
		External:      true,
		StartedAt:     time.Now().UTC().Format(time.RFC3339),
	}
	if err := UpsertSession(paths, ext); err != nil {
		t.Fatalf("UpsertSession: %v", err)
	}
	// Upserting another ID for the same live PID+ProcStartTime+Kind deduplicates.
	ext2 := ext
	ext2.ID = "cli-serve-ext-dup"
	if err := UpsertSession(paths, ext2); err != nil {
		t.Fatalf("UpsertSession dup: %v", err)
	}
	reconciled, err := ReconcileSessions(paths)
	if err != nil {
		t.Fatalf("ReconcileSessions: %v", err)
	}
	if len(reconciled) != 1 || reconciled[0].ID != ext2.ID {
		t.Fatalf("ReconcileSessions = %+v, want single deduplicated entry %q", reconciled, ext2.ID)
	}

	// RefreshDetached picks up the externally started server automatically.
	rt.RefreshDetached(context.Background())
	status := rt.ServerStatus()
	if !status.Running || status.Address != "127.0.0.1:18080" {
		t.Fatalf("ServerStatus after RefreshDetached = %+v, want running on 127.0.0.1:18080", status)
	}
}

func TestDetachedServeIPv6BeforeLog(t *testing.T) {
	ln, err := net.Listen("tcp6", "[::1]:0")
	if err != nil {
		t.Skipf("IPv6 loopback unavailable: %v", err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
	}), ReadHeaderTimeout: time.Second}
	go func() { _ = srv.Serve(ln) }()
	defer func() { _ = srv.Close() }()
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	got, err := waitDetachedServeReady(ctx, "", "::1", ln.Addr().(*net.TCPAddr).Port, nil)
	if err != nil || got != ln.Addr().String() {
		t.Fatalf("got %q, %v, want %s", got, err, ln.Addr())
	}
}
