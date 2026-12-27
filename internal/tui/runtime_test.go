package tui

import (
	"context"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file provides the hermetic RuntimeManager test suite: the router
// server lifecycle (ephemeral port, bind policy, auth), the StopInstance
// deadlock regression (the exit-result channel is owned by the watcher
// goroutine — StopInstance must NEVER read it), the external-lease
// PID-recycling guard and the ExplainRun no-install invariant. No engine
// binary, no network beyond loopback.

// newTestRuntime builds a RuntimeManager over a temp-rooted service.
func newTestRuntime(t *testing.T) (*Service, *RuntimeManager) {
	t.Helper()
	svc, err := NewService(ServiceConfig{
		Paths:               config.PathsFromRoot(t.TempDir()),
		DisableEmbeddedKeys: true,
	})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	svc.prober = testTUIProber()
	return svc, NewRuntimeManager(svc)
}

// ---------------------------------------------------------------------------
// Router server lifecycle.
// ---------------------------------------------------------------------------

func TestRouterStartupDeadline(t *testing.T) {
	for _, tc := range []struct {
		name                string
		load, startup, want time.Duration
	}{
		{"large cold models", 0, 0, 7 * time.Minute},
		{"short request", 10 * time.Second, 0, 5 * time.Minute},
		{"explicit startup", 0, 30 * time.Second, 30 * time.Second},
		{"long request", 9 * time.Minute, time.Minute, 9 * time.Minute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, rt := newTestRuntime(t)
			zero := 0
			opts := ServerStartOpts{Host: "127.0.0.1", Port: &zero, LoadTimeout: tc.load, StartupTimeout: tc.startup}
			if err := rt.StartServer(t.Context(), opts); err != nil {
				t.Fatal(err)
			}
			defer func() { _ = rt.StopServer(t.Context()) }()
			rt.mu.Lock()
			sup := rt.serverSup
			rt.mu.Unlock()
			if got := sup.EffectiveStartupTimeout(adapters.Workload{}); got != tc.want {
				t.Fatalf("supervisor readiness deadline = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestServerStartReservesLifecycleThroughBindFailure(t *testing.T) {
	svc, rt := newTestRuntime(t)
	t.Setenv("PATH", t.TempDir())
	// Hold startup in a multi-model hardware probe while the port belongs
	// to another process. A competing start must not take over the runtime.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	entered, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	svc.prober = &hwdetect.Prober{Clock: func() time.Time {
		once.Do(func() { close(entered); <-release })
		return time.Now()
	}}
	port := ln.Addr().(*net.TCPAddr).Port
	opts := ServerStartOpts{Host: "127.0.0.1", Port: &port, MaxLoaded: 2}
	done := make(chan error, 1)
	go func() { done <- rt.StartServer(t.Context(), opts) }()
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		close(release)
		t.Fatal("startup never reached the probe")
	}
	if !rt.HasActiveRuntime() || rt.CanDetach() {
		t.Error("quit would abandon a startup")
	}
	zero := 0
	if err := rt.StartServer(t.Context(), ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != errServerTransition {
		t.Errorf("overlapping start: %v", err)
	}
	if err := rt.StopServer(t.Context()); err != errServerTransition {
		t.Errorf("overlapping stop: %v", err)
	}
	close(release)
	if err := <-done; err == nil || !strings.Contains(err.Error(), "listen") || rt.HasActiveRuntime() {
		t.Fatalf("failed bind did not release the runtime: %v", err)
	}
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	if err := rt.StartServer(t.Context(), opts); err != nil {
		t.Fatalf("retry: %v", err)
	}
	if err := rt.StopServer(t.Context()); err != nil {
		t.Fatal(err)
	}
}

func TestServerStartStopEphemeralPort(t *testing.T) {
	_, rt := newTestRuntime(t)
	t.Setenv("LLMMGR_API_KEY", "") // hermetic: no ambient key
	ctx := context.Background()

	zero := 0
	if err := rt.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	stopped := false
	defer func() {
		if !stopped {
			_ = rt.StopServer(ctx)
		}
	}()

	st := rt.ServerStatus()
	if !st.Running {
		t.Fatal("server not running after StartServer")
	}
	if st.AuthEnabled {
		t.Error("AuthEnabled = true without a key")
	}
	if !strings.HasPrefix(st.Address, "127.0.0.1:") || strings.HasSuffix(st.Address, ":0") {
		t.Errorf("Address = %q, want a real 127.0.0.1 port", st.Address)
	}
	if st.StartedAt.IsZero() {
		t.Error("StartedAt is zero")
	}

	// /healthz is always open (ARCHITECTURE.md §9).
	summary, err := rt.ProbeServer(ctx, "/healthz")
	if err != nil {
		t.Fatalf("ProbeServer(/healthz): %v", err)
	}
	if !strings.Contains(summary, "HTTP 200") {
		t.Errorf("healthz summary = %q, want HTTP 200", summary)
	}
	// The empty catalog answers /v1/models with an empty model list.
	summary, err = rt.ProbeServer(ctx, "/v1/models")
	if err != nil {
		t.Fatalf("ProbeServer(/v1/models): %v", err)
	}
	if !strings.Contains(summary, "HTTP 200") || !strings.Contains(summary, "0 model(s)") {
		t.Errorf("models summary = %q, want HTTP 200 with 0 model(s)", summary)
	}

	// A second StartServer is rejected while one is running.
	if err := rt.StartServer(ctx, ServerStartOpts{}); err == nil {
		t.Error("second StartServer succeeded; want already-running error")
	}

	// The instance table shows the running server row.
	found := false
	for _, info := range rt.ListInstances(ctx) {
		if info.InstanceID == "router-server" && info.Source == "tui-router" && info.State == "running" {
			found = true
		}
	}
	if !found {
		t.Error("ListInstances missing the router-server row")
	}

	if err := rt.StopServer(ctx); err != nil {
		t.Fatalf("StopServer: %v", err)
	}
	stopped = true
	if rt.ServerStatus().Running {
		t.Error("server still running after StopServer")
	}
	if err := rt.StopServer(ctx); err == nil {
		t.Error("second StopServer succeeded; want not-running error")
	}
}

func TestServerBindPolicyNonLoopbackRequiresKey(t *testing.T) {
	_, rt := newTestRuntime(t)
	t.Setenv("LLMMGR_API_KEY", "")
	ctx := context.Background()
	zero := 0

	// Non-loopback bind WITHOUT a key is rejected before binding.
	err := rt.StartServer(ctx, ServerStartOpts{Host: "0.0.0.0", Port: &zero})
	if err == nil {
		_ = rt.StopServer(ctx)
		t.Fatal("non-loopback bind without a key succeeded; want rejection")
	}
	if rt.ServerStatus().Running {
		t.Error("server running after a rejected bind")
	}

	// Non-loopback bind WITH a key starts; the protected surface is
	// authenticated and the key is never rendered.
	const apiKey = "test-bearer-key-0123456789"
	if err := rt.StartServer(ctx, ServerStartOpts{Host: "0.0.0.0", Port: &zero, APIKey: apiKey}); err != nil {
		t.Fatalf("StartServer with key: %v", err)
	}
	defer func() {
		if err := rt.StopServer(ctx); err != nil {
			t.Errorf("StopServer: %v", err)
		}
	}()
	st := rt.ServerStatus()
	if !st.Running || !st.AuthEnabled {
		t.Fatalf("Running=%v AuthEnabled=%v, want both true", st.Running, st.AuthEnabled)
	}

	addr := "http://" + st.Address
	// Unauthenticated /v1/models is rejected (401).
	resp, err := http.Get(addr + "/v1/models") //nolint:noctx // test probe
	if err != nil {
		t.Fatalf("unauthenticated probe: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("unauthenticated /v1/models = %d, want 401", resp.StatusCode)
	}
	// The authenticated probe (RuntimeManager carries the key in the
	// request header only) succeeds.
	summary, err := rt.ProbeServer(ctx, "/v1/models")
	if err != nil {
		t.Fatalf("authenticated ProbeServer: %v", err)
	}
	if !strings.Contains(summary, "HTTP 200") {
		t.Errorf("authenticated summary = %q, want HTTP 200", summary)
	}
	if strings.Contains(summary, apiKey) {
		t.Error("probe summary leaked the API key")
	}
}

func TestServerConfiguredBindPortTriState(t *testing.T) {
	svc, rt := newTestRuntime(t)
	t.Setenv("LLMMGR_API_KEY", "")
	ctx := context.Background()

	// Port nil keeps the CONFIGURED bind (router.bind). Bind 127.0.0.1:0
	// selects an ephemeral port through the configured path.
	cfg := svc.GetConfig()
	cfg.Router.Bind = "127.0.0.1:0"
	if err := svc.SaveConfig(&cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	if err := rt.StartServer(ctx, ServerStartOpts{}); err != nil {
		t.Fatalf("StartServer with configured bind: %v", err)
	}
	defer func() { _ = rt.StopServer(ctx) }()
	st := rt.ServerStatus()
	if !st.Running || strings.HasSuffix(st.Address, ":0") {
		t.Fatalf("Running=%v Address=%q, want a real ephemeral port", st.Running, st.Address)
	}

	// An explicit Port pointer overrides the configured bind.
	if err := rt.StopServer(ctx); err != nil {
		t.Fatalf("StopServer: %v", err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve free port: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	if err := rt.StartServer(ctx, ServerStartOpts{Port: &port}); err != nil {
		t.Fatalf("StartServer with explicit port: %v", err)
	}
	if got, want := rt.ServerStatus().Address, net.JoinHostPort("127.0.0.1", strconv.Itoa(port)); got != want {
		t.Errorf("Address = %q, want the explicit port %q", got, want)
	}
}

// ---------------------------------------------------------------------------
// StopInstance: the deadlock regression.
// ---------------------------------------------------------------------------

// neverExitHandle is a ProcessHandle whose Wait channel NEVER receives an
// exit result: the exact shape that deadlocked the old StopInstance (it
// read <-rh.handle.Wait() while the run watcher goroutine owned the only
// result).
type neverExitHandle struct {
	mu     sync.Mutex
	state  adapters.InstanceState
	stops  int
	waitCh chan adapters.ExitResult
}

func newNeverExitHandle() *neverExitHandle {
	return &neverExitHandle{state: adapters.StateReady, waitCh: make(chan adapters.ExitResult)}
}

func (h *neverExitHandle) ID() string                  { return "deadlock-fake" }
func (h *neverExitHandle) Workload() adapters.Workload { return adapters.Workload{} }
func (h *neverExitHandle) ResidencyKey() string        { return "deadlock-fake-key" }
func (h *neverExitHandle) Endpoint() string            { return "http://127.0.0.1:1" }
func (h *neverExitHandle) PID() int                    { return 424242 }
func (h *neverExitHandle) LogPath() string             { return "" }
func (h *neverExitHandle) LogTail(int) string          { return "" }
func (h *neverExitHandle) Wait() <-chan adapters.ExitResult {
	return h.waitCh
}
func (h *neverExitHandle) State() adapters.InstanceState {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.state
}
func (h *neverExitHandle) Stop(context.Context) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.stops++
	h.state = adapters.StateStopped
	return nil
}

func TestStopInstanceDoesNotWaitForExitResult(t *testing.T) {
	_, rt := newTestRuntime(t)
	ctx := context.Background()

	fh := newNeverExitHandle()
	rt.mu.Lock()
	rt.runs[fh.ID()] = &runHandle{
		info:   InstanceInfo{InstanceID: fh.ID(), Source: "tui-run", Managed: true},
		handle: fh,
		cancel: func() {},
	}
	rt.mu.Unlock()

	done := make(chan error, 1)
	go func() { done <- rt.StopInstance(ctx, fh.ID()) }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("StopInstance: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("StopInstance deadlocked waiting for the exit result (the old <-rh.handle.Wait() bug)")
	}

	fh.mu.Lock()
	stops := fh.stops
	fh.mu.Unlock()
	if stops != 1 {
		t.Errorf("handle.Stop called %d times, want 1", stops)
	}
	rt.mu.Lock()
	_, still := rt.runs[fh.ID()]
	rt.mu.Unlock()
	if still {
		t.Error("instance still registered after StopInstance")
	}
	// Stopping an unmanaged instance is an error, not a panic.
	if err := rt.StopInstance(ctx, "nope"); err == nil {
		t.Error("StopInstance(nope) succeeded; want not-managed error")
	}
}

// ---------------------------------------------------------------------------
// External lease PID-recycling guard.
// ---------------------------------------------------------------------------

func TestStopExternalLeaseRejectsRecycledPID(t *testing.T) {
	_, rt := newTestRuntime(t)
	ctx := context.Background()

	// A lease pointing at THIS process with a bogus start time must be
	// refused (the PID was "recycled"); the process must survive.
	lease := store.ProcessLease{LeaseID: "lease-recycled", PID: os.Getpid(), ProcStartTime: 12345}
	err := rt.StopExternalLease(ctx, lease)
	if err == nil || !strings.Contains(err.Error(), "recycled") {
		t.Fatalf("StopExternalLease(recycled) = %v, want a recycling refusal", err)
	}

	// A lease without a live PID is refused without any signalling.
	if err := rt.StopExternalLease(ctx, store.ProcessLease{LeaseID: "lease-nopid", PID: 0}); err == nil {
		t.Error("StopExternalLease(PID 0) succeeded; want error")
	}

	// A PID that cannot exist (beyond any plausible pid_max) is "gone".
	if err := rt.StopExternalLease(ctx, store.ProcessLease{LeaseID: "lease-gone", PID: 1 << 30}); err == nil {
		t.Error("StopExternalLease(gone pid) succeeded; want error")
	}
}

// ---------------------------------------------------------------------------
// Run resolution: no-install invariants.
// ---------------------------------------------------------------------------

func TestExplainRunNeverInstallsOrPulls(t *testing.T) {
	svc, rt := newTestRuntime(t)
	ctx := context.Background()

	// An unknown ref with AllowPull=false fails on the LOCAL lookup:
	// nothing is pulled and no engine is installed.
	_, err := rt.ExplainRun(ctx, RunModelOpts{Ref: "hf/definitely-missing-org-xyz123/no-such-model", AllowPull: false})
	if err == nil || !strings.Contains(err.Error(), "resolve model") {
		t.Fatalf("ExplainRun(unknown, no pull) = %v, want a resolve-model error", err)
	}
	models, err := svc.ListModels(ctx)
	if err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	if len(models) != 0 {
		t.Errorf("ExplainRun pulled/installed %d model(s); want none", len(models))
	}

	// An empty ref is rejected before anything else.
	if _, err := rt.ExplainRun(ctx, RunModelOpts{}); err == nil {
		t.Error("ExplainRun(empty ref) succeeded; want error")
	}
	// StartModelRun shares the same lookup prefix: an unknown ref with
	// AllowPull=false never reaches the network or the engine layer.
	if _, err := rt.StartModelRun(ctx, RunModelOpts{Ref: "hf/definitely-missing-org-xyz123/no-such-model"}); err == nil {
		t.Error("StartModelRun(unknown, no pull) succeeded; want error")
	}
}

func TestRuntimeEventsNeverBlockProducer(t *testing.T) {
	_, rt := newTestRuntime(t)
	// The event channel is bounded (64): emitting more events than the
	// capacity must DROP, never block the engine lifecycle callback.
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 500; i++ {
			rt.emit(EventRun, "flood", "x")
		}
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("emit blocked on a full event channel")
	}
	drained := 0
	for {
		select {
		case <-rt.events:
			drained++
		default:
			goto drained
		}
	}
drained:
	if drained == 0 {
		t.Error("no events survived the flood; want at least one")
	}
	if drained > 64 {
		t.Errorf("drained %d events; want at most the channel capacity 64", drained)
	}
}

func TestActiveSummaryDuringServerTransition(t *testing.T) {
	_, rt := newTestRuntime(t)
	rt.mu.Lock()
	rt.beginServerTransitionLocked("starting")
	rt.mu.Unlock()
	if !rt.HasActiveRuntime() {
		t.Fatal("HasActiveRuntime = false during starting transition")
	}
	if got := rt.ActiveSummary(); got != "router server (starting)" {
		t.Errorf("ActiveSummary(starting) = %q, want %q", got, "router server (starting)")
	}
	rt.endServerTransition()

	rt.mu.Lock()
	rt.beginServerTransitionLocked("stopping")
	rt.mu.Unlock()
	if got := rt.ActiveSummary(); got != "router server (stopping)" {
		t.Errorf("ActiveSummary(stopping) = %q, want %q", got, "router server (stopping)")
	}
	rt.endServerTransition()

	if got := rt.ActiveSummary(); got != "no active runtime" {
		t.Errorf("ActiveSummary(idle) = %q, want %q", got, "no active runtime")
	}
}
