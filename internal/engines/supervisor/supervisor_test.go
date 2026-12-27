package supervisor

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Test 1 — happy path + full lease lifecycle: spawn helper → starting →
// ready, lease present in engineInventory.json with matching PID and start
// time, HTTP health works, Stop() sends SIGTERM, the child exits 0, the
// state is stopped, Wait() delivers the intentional ExitResult and the
// lease is removed from engineInventory.json.
func TestSupervisorHappyPathAndLeaseLifecycle(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
	})
	mustRegister(t, reg, helperAdapterFor("ready-after-ticks", "--ticks", "3"))

	w := helperWorkload("happy-instance")
	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	// Ready + identity.
	if got := h.State(); got != adapters.StateReady {
		t.Fatalf("state after Start = %q, want %q", got, adapters.StateReady)
	}
	if h.PID() <= 0 {
		t.Fatalf("PID = %d, want > 0", h.PID())
	}
	if !store.ProcessAlive(h.PID()) {
		t.Fatalf("child pid %d is not alive after Start", h.PID())
	}
	if h.ID() == "" || h.ResidencyKey() == "" || h.Workload().ID != w.ID {
		t.Fatalf("handle identity broken: id=%q key=%q workload=%q", h.ID(), h.ResidencyKey(), h.Workload().ID)
	}
	if !strings.HasPrefix(h.Endpoint(), "http://127.0.0.1:") {
		t.Fatalf("endpoint %q is not a loopback URL", h.Endpoint())
	}

	// Lease: present, matching PID + start identity, ready state.
	leases := readLeases(t, paths)
	lease := findLease(leases, h.ID())
	if lease == nil {
		t.Fatalf("no lease for instance %q in engineInventory.json (leases: %+v)", h.ID(), leases)
	}
	if lease.PID != h.PID() {
		t.Errorf("lease pid = %d, want %d", lease.PID, h.PID())
	}
	startTime, err := store.ReadProcStartTime(h.PID())
	if err != nil {
		t.Fatalf("read proc start time: %v", err)
	}
	if lease.ProcStartTime != startTime {
		t.Errorf("lease proc_start_time = %d, want %d", lease.ProcStartTime, startTime)
	}
	if lease.State != string(adapters.StateReady) {
		t.Errorf("lease state = %q, want %q", lease.State, adapters.StateReady)
	}
	if wantEndpoint := strings.TrimPrefix(h.Endpoint(), "http://"); lease.Endpoint != wantEndpoint {
		t.Errorf("lease endpoint = %q, want %q", lease.Endpoint, wantEndpoint)
	}
	if lease.WorkloadID != w.ID || lease.ModelSetDigest != w.ModelSet.SetDigest || lease.EngineDigest != w.Engine.Digest {
		t.Errorf("lease identity fields wrong: %+v", lease)
	}

	// HTTP request works against the child endpoint.
	resp, err := http.Get(h.Endpoint() + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status = %d, want 200", resp.StatusCode)
	}

	// State events: starting → ready so far.
	if got := rec.states(); len(got) < 2 || got[0] != adapters.StateStarting || got[1] != adapters.StateReady {
		t.Fatalf("state events so far = %v, want [starting ready ...]", got)
	}

	// Intentional shutdown.
	stopCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if got := h.State(); got != adapters.StateStopped {
		t.Fatalf("state after Stop = %q, want %q", got, adapters.StateStopped)
	}
	if store.ProcessAlive(h.PID()) {
		t.Errorf("child pid %d still alive after Stop", h.PID())
	}

	// Wait delivers exactly one intentional ExitResult with exit code 0.
	select {
	case result := <-h.Wait():
		if !result.Intentional {
			t.Errorf("ExitResult.Intentional = false, want true")
		}
		if result.ExitCode != 0 {
			t.Errorf("ExitResult.ExitCode = %d, want 0", result.ExitCode)
		}
		if result.Signal != "" {
			t.Errorf("ExitResult.Signal = %q, want empty (graceful exit)", result.Signal)
		}
		if result.Classified.Class != adapters.ErrClassNone {
			t.Errorf("ExitResult.Classified.Class = %q, want %q", result.Classified.Class, adapters.ErrClassNone)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Wait() delivered no ExitResult after Stop")
	}

	// Lease removed from engineInventory.json.
	leases = readLeases(t, paths)
	if lease := findLease(leases, h.ID()); lease != nil {
		t.Errorf("lease %q still present after Stop: %+v", h.ID(), lease)
	}

	// Full state event sequence: starting → ready → stopping → stopped.
	want := []adapters.InstanceState{
		adapters.StateStarting, adapters.StateReady,
		adapters.StateStopping, adapters.StateStopped,
	}
	if got := rec.states(); !equalStates(got, want) {
		t.Errorf("state events = %v, want %v", got, want)
	}

	// The per-instance log file exists under paths.LogsDir().
	if _, err := os.Stat(h.LogPath()); err != nil {
		t.Errorf("log file %q missing: %v", h.LogPath(), err)
	}
	if _, err := sup.ReadLogFile(h.ID(), 0); err != nil {
		t.Errorf("ReadLogFile(%q): %v", h.ID(), err)
	}
}

// Test 2 — fast crash race: the child crashes ~15ms after spawn printing
// "CUDA error: out of memory". With StartupTimeout = 30s, Start must fail
// in < 2s with a *StartError carrying ErrClassInsufficientMemory, the lease
// must be removed and the log file must be preserved for ReadLogFile.
func TestSupervisorFastCrashReturnsImmediately(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.StartupTimeout = 30 * time.Second // must NOT be waited out
	})
	mustRegister(t, reg, helperAdapterFor("crash-oom"))

	start := time.Now()
	h, err := sup.Start(context.Background(), helperWorkload("crash-oom"))
	elapsed := time.Since(start)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned a handle for a crashing child")
	}
	if elapsed >= 2*time.Second {
		t.Fatalf("Start took %s for a 15ms crash (must return immediately, not wait out the 30s timeout)", elapsed)
	}

	var startErr *StartError
	if !errors.As(err, &startErr) {
		t.Fatalf("Start error = %T (%v), want *StartError", err, err)
	}
	if startErr.Classified.Class != adapters.ErrClassInsufficientMemory {
		t.Errorf("classified class = %q, want %q (summary %q)",
			startErr.Classified.Class, adapters.ErrClassInsufficientMemory, startErr.Classified.Summary)
	}
	if startErr.Classified.Retryable {
		t.Error("insufficient-memory must not be retryable")
	}
	if !strings.Contains(startErr.StderrTail, "out of memory") {
		t.Errorf("StartError.StderrTail lacks the OOM line: %q", startErr.StderrTail)
	}
	if startErr.Exit == nil || startErr.Exit.Intentional {
		t.Errorf("StartError.Exit = %+v, want a non-intentional exit", startErr.Exit)
	}

	// Lease removed (the crash reap path).
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after crash = %+v, want none", leases)
	}

	// The log file survived for `llmmgr logs` (last failed start).
	logText, err := sup.ReadLogFile(startErr.InstanceID, 0)
	if err != nil {
		t.Fatalf("ReadLogFile: %v", err)
	}
	if !strings.Contains(logText, "CUDA error: out of memory") {
		t.Errorf("log file lacks the crash line: %q", logText)
	}
}

// Test 3 — ephemeral port bind-race retry: the first attempt exits with
// "address already in use" (ErrClassAddressInUse, retryable); the second
// attempt succeeds with a fresh port and Start returns a ready handle.
func TestSupervisorPortBindRaceRetry(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "bind-race.marker")
	sup, reg, paths := newTestSupervisor(t, nil)
	mustRegister(t, reg, newHelperAdapter(func(_ adapters.Workload, _ string, port int) []string {
		return []string{
			"crash-addr-in-use-once",
			"--marker", marker,
			"--port", fmt.Sprint(port),
			"--ticks", "2",
		}
	}))

	h, err := sup.Start(context.Background(), helperWorkload("bind-race"))
	if err != nil {
		t.Fatalf("Start (with one retryable bind race): %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })
	if got := h.State(); got != adapters.StateReady {
		t.Fatalf("state = %q, want ready", got)
	}

	// The retry is visible in the persisted log.
	logText, err := sup.ReadLogFile(h.ID(), 0)
	if err != nil {
		t.Fatalf("ReadLogFile: %v", err)
	}
	if !strings.Contains(logText, "retryable address-in-use bind race") {
		t.Errorf("log lacks the retry marker: %q", logText)
	}
	if !strings.Contains(logText, "address already in use") {
		t.Errorf("log lacks the bind-race stderr: %q", logText)
	}

	// Exactly one lease exists (the failed attempt's was removed).
	leases := readLeases(t, paths)
	if len(leases) != 1 || leases[0].LeaseID != h.ID() {
		t.Errorf("leases = %+v, want exactly one for %q", leases, h.ID())
	}
}

func TestSupervisorRechecksRevocationsBeforeEverySpawn(t *testing.T) {
	for _, revokedAt := range []int{1, 2} {
		t.Run(fmt.Sprintf("attempt-%d", revokedAt), func(t *testing.T) {
			w := helperWorkload("cached-engine")
			revoked := errors.New("engine revoked after catalog resolution")
			checks := 0
			sup, reg, paths := newTestSupervisor(t, func(c *Config) {
				c.CheckLaunchRevocations = func(ctx context.Context, mgr *store.Manager, engine adapters.EngineRef) error {
					if ctx != t.Context() || mgr != c.Store || engine.Digest != w.Engine.Digest {
						t.Fatal("wrong launch identity or context")
					}
					checks++
					if checks == revokedAt {
						return revoked
					}
					return nil
				}
			})
			marker := filepath.Join(t.TempDir(), "spawned")
			mustRegister(t, reg, helperAdapterFor("crash-addr-in-use-once", "--marker", marker))
			h, err := sup.Start(t.Context(), w)
			if h != nil {
				stopHandle(t, h)
				t.Fatal("started a revoked engine")
			}
			if !errors.Is(err, revoked) || checks != revokedAt || len(readLeases(t, paths)) != 0 {
				t.Fatalf("checks=%d, expected rejection on attempt %d without leases: %v", checks, revokedAt, err)
			}
			log, err := sup.ReadLogFile("cached-engine-1", 0)
			if err != nil || !strings.Contains(log, revoked.Error()) {
				t.Fatalf("missing pre-launch diagnostic: %q, %v", log, err)
			}
			if _, err := os.Stat(marker); (revokedAt == 1 && !os.IsNotExist(err)) || (revokedAt == 2 && err != nil) {
				t.Fatalf("unexpected spawn marker on attempt %d: %v", revokedAt, err)
			}
		})
	}
}

// Test 4 — stubborn child SIGKILL escalation: the child ignores SIGTERM;
// with ShutdownGrace = 150ms, Stop must escalate to SIGKILL on the process
// group, reap cleanly and remove the lease.
func TestSupervisorStubbornChildSIGKILLEscalation(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.ShutdownGrace = 150 * time.Millisecond
	})
	mustRegister(t, reg, helperAdapterFor("ignore-sigterm"))

	h, err := sup.Start(context.Background(), helperWorkload("stubborn"))
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	stopCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	start := time.Now()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	elapsed := time.Since(start)
	if elapsed < 100*time.Millisecond {
		t.Errorf("Stop returned after %s; the SIGTERM grace period should have been honored before escalation", elapsed)
	}
	if got := h.State(); got != adapters.StateStopped {
		t.Fatalf("state = %q, want stopped", got)
	}
	if store.ProcessAlive(h.PID()) {
		t.Errorf("child pid %d survived SIGKILL escalation", h.PID())
	}

	select {
	case result := <-h.Wait():
		if result.Signal != "SIGKILL" {
			t.Errorf("ExitResult.Signal = %q, want SIGKILL", result.Signal)
		}
		if !result.Intentional {
			t.Error("escalated shutdown must still be intentional")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Wait() delivered no ExitResult")
	}

	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after SIGKILL reap = %+v, want none", leases)
	}
}

// Test 5 — startup cancellation: the child is stuck serving 503 Loading;
// cancelling the Start context must kill and reap the child cleanly and
// remove the lease.
func TestSupervisorStartupCancellation(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, nil)
	// 100000 ticks ≈ 2.8h of 503 Loading: the child never becomes ready.
	mustRegister(t, reg, helperAdapterFor("ready-after-ticks", "--ticks", "100000"))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	type startResult struct {
		h   adapters.ProcessHandle
		err error
	}
	resultCh := make(chan startResult, 1)
	go func() {
		h, err := sup.Start(ctx, helperWorkload("slow-loader"))
		resultCh <- startResult{h, err}
	}()

	// Wait until the lease appears (the child is spawned and loading).
	var childPID int
	ok := waitFor(10*time.Second, func() bool {
		for _, lease := range readLeases(t, paths) {
			if lease.WorkloadID == "slow-loader" {
				childPID = lease.PID
				return true
			}
		}
		return false
	})
	if !ok {
		t.Fatal("lease never appeared for the slow-loading child")
	}
	if !store.ProcessAlive(childPID) {
		t.Fatalf("child pid %d not alive while loading", childPID)
	}

	// Cancel the startup.
	cancel()
	select {
	case res := <-resultCh:
		if res.h != nil {
			stopHandle(t, res.h)
			t.Fatal("Start returned a handle despite cancellation")
		}
		if !errors.Is(res.err, context.Canceled) {
			t.Fatalf("Start error = %v, want context.Canceled", res.err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("Start did not return after context cancellation")
	}

	// The child was killed and reaped cleanly.
	if !waitFor(10*time.Second, func() bool { return processGone(childPID) }) {
		t.Errorf("child pid %d survived startup cancellation", childPID)
	}
	// The lease was released.
	if !waitFor(10*time.Second, func() bool {
		for _, lease := range readLeases(t, paths) {
			if lease.PID == childPID {
				return false
			}
		}
		return true
	}) {
		t.Errorf("lease for pid %d still present after cancellation", childPID)
	}
}

// Test 7 — bounded log ring & no pipe deadlock: the child writes 512 KiB
// (256 KiB stdout + 256 KiB stderr) before becoming ready. The supervisor
// must not deadlock, LogTail must stay bounded to the ring capacity, and
// the full output must be preserved in the log file.
func TestSupervisorBoundedRingNoDeadlock(t *testing.T) {
	sup, reg, _ := newTestSupervisor(t, nil)
	mustRegister(t, reg, helperAdapterFor("chatty", "--kib", "256"))

	h, err := sup.Start(context.Background(), helperWorkload("chatty"))
	if err != nil {
		t.Fatalf("Start (512 KiB chatty child): %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	// The diagnostic ring stays bounded to its capacity.
	tail := h.LogTail(DefaultRingBytes)
	if len(tail) > DefaultRingBytes {
		t.Errorf("LogTail returned %d bytes, ring capacity is %d", len(tail), DefaultRingBytes)
	}
	if len(tail) == 0 {
		t.Error("LogTail is empty despite 512 KiB of child output")
	}
	// A larger request is still capped at the ring content.
	if got := len(h.LogTail(1 << 20)); got > DefaultRingBytes {
		t.Errorf("LogTail(1MiB) returned %d bytes, want <= %d", got, DefaultRingBytes)
	}

	if err := h.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}

	// The full output is preserved in the per-instance log file.
	logText, err := sup.ReadLogFile(h.ID(), 0)
	if err != nil {
		t.Fatalf("ReadLogFile: %v", err)
	}
	if len(logText) < 512*1024 {
		t.Errorf("log file holds %d bytes, want >= 512 KiB of child output", len(logText))
	}
	if !strings.Contains(logText, "chatty: stdout stream complete") {
		t.Error("log file lacks the stdout completion marker")
	}
	if !strings.Contains(logText, "chatty: stderr stream complete") {
		t.Error("log file lacks the stderr completion marker")
	}
}

// TestSupervisorNilStoreInMemoryOperation: a supervisor without a store runs
// purely in-memory (no lease persistence) but supervises correctly.
func TestSupervisorNilStoreInMemoryOperation(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	sup, err := NewSupervisor(Config{
		Paths:              paths,
		Store:              nil,
		Registry:           newRegistryWith(t, helperAdapterFor("ready-after-ticks", "--ticks", "1")),
		StartupTimeout:     30 * time.Second,
		HealthPollInterval: 20 * time.Millisecond,
		ShutdownGrace:      2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}
	h, err := sup.Start(context.Background(), helperWorkload("nil-store"))
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })
	if _, err := sup.ListLeases(context.Background()); err == nil {
		t.Error("ListLeases without a store must fail loudly")
	}
	if err := h.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
}

// TestNewSupervisorValidation rejects unusable configurations.
func TestNewSupervisorValidation(t *testing.T) {
	if _, err := NewSupervisor(Config{Paths: config.PathsFromRoot(t.TempDir())}); err == nil {
		t.Error("nil Registry must be rejected")
	}
	if _, err := NewSupervisor(Config{Registry: newRegistryWith(t)}); err == nil {
		t.Error("zero-value Paths (empty logs dir) must be rejected")
	}
}

// TestStartInvalidWorkloadAndUnknownAdapter verifies pre-spawn rejection.
func TestStartInvalidWorkloadAndUnknownAdapter(t *testing.T) {
	sup, _, _ := newTestSupervisor(t, nil)

	bad := helperWorkload("bad")
	bad.ModelSet.SetDigest = "not-a-digest"
	if _, err := sup.Start(context.Background(), bad); err == nil {
		t.Error("invalid workload must be rejected before spawn")
	}

	unknown := helperWorkload("unknown-adapter")
	unknown.Engine.Adapter = "no-such-adapter"
	if _, err := sup.Start(context.Background(), unknown); err == nil {
		t.Error("unknown adapter must be rejected before spawn")
	}
}

// TestRingBufferBounded verifies the bounded circular buffer semantics.
func TestRingBufferBounded(t *testing.T) {
	r := NewRingBuffer(16)
	if r.Cap() != 16 {
		t.Fatalf("cap = %d, want 16", r.Cap())
	}
	if _, err := r.Write([]byte("hello")); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if got := string(r.Tail(100)); got != "hello" {
		t.Errorf("Tail = %q, want %q", got, "hello")
	}
	if _, err := r.Write([]byte("0123456789ABCDEFGHIJ")); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if r.Len() != 16 {
		t.Errorf("Len = %d, want 16 (bounded)", r.Len())
	}
	// "hello" + "0123456789ABCDEFGHIJ" = 25 bytes; the ring keeps the
	// last 16: "456789ABCDEFGHIJ".
	if got, want := string(r.Tail(16)), "456789ABCDEFGHIJ"; got != want {
		t.Errorf("Tail = %q, want %q", got, want)
	}
	if got := string(r.Tail(0)); got != "" {
		t.Errorf("Tail(0) = %q, want empty", got)
	}
	// Default capacity fallback.
	if def := NewRingBuffer(0); def.Cap() != DefaultRingBytes {
		t.Errorf("NewRingBuffer(0).Cap() = %d, want %d", def.Cap(), DefaultRingBytes)
	}
}

// TestSanitizeInstanceBase verifies log-file-name safety of instance IDs.
func TestSanitizeInstanceBase(t *testing.T) {
	cases := map[string]string{
		"simple":     "simple",
		"with/slash": "with-slash",
		"with space": "with-space",
		"../escape":  "..-escape",
		"":           "instance",
		// Each non-alphanumeric rune becomes one '-': ':' + ä + ö + ü.
		"unicode:äöü":   "unicode----",
		"dot.and_under": "dot.and_under",
	}
	for in, want := range cases {
		if got := sanitizeInstanceBase(in); got != want {
			t.Errorf("sanitizeInstanceBase(%q) = %q, want %q", in, got, want)
		}
	}
	long := strings.Repeat("x", maxInstanceBaseLen+50)
	if got := sanitizeInstanceBase(long); len([]rune(got)) != maxInstanceBaseLen {
		t.Errorf("long id sanitized to %d runes, want %d", len([]rune(got)), maxInstanceBaseLen)
	}
}

// TestReadLogFileRejectsTraversal verifies the `logs` seam cannot escape
// the logs directory.
func TestReadLogFileRejectsTraversal(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	sup, err := NewSupervisor(Config{Paths: paths, Registry: newRegistryWith(t)})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}
	for _, bad := range []string{"../evil", "a/b", "", ".", ".."} {
		if _, err := sup.ReadLogFile(bad, 100); err == nil {
			t.Errorf("ReadLogFile(%q) must be rejected", bad)
		}
	}
}

func TestReadLogFileTail(t *testing.T) {
	sup, _, paths := newTestSupervisor(t, nil)
	if _, err := sup.ReadLogFile("missing", 4); err == nil || !strings.Contains(err.Error(), "no log file") {
		t.Fatalf("missing log: %v", err)
	}
	if err := os.MkdirAll(paths.LogsDir(), 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(paths.LogsDir(), "test.log")
	for _, content := range []string{"", "prefix\nlast line\n"} {
		if err := os.WriteFile(path, []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		for _, limit := range []int{-1, 0, 1, 7, len(content), len(content) + 1} {
			want := content
			if limit > 0 && len(content) > limit {
				want = content[len(content)-limit:]
			}
			if got, err := sup.ReadLogFile("test", limit); err != nil || got != want {
				t.Errorf("limit %d: got %q, %v, want %q", limit, got, err, want)
			}
		}
	}
}

func BenchmarkReadLogFileTail(b *testing.B) {
	paths := config.PathsFromRoot(b.TempDir())
	sup := &Supervisor{paths: paths}
	if err := os.MkdirAll(paths.LogsDir(), 0700); err != nil {
		b.Fatal(err)
	}
	path := filepath.Join(paths.LogsDir(), "test.log")
	if err := os.WriteFile(path, nil, 0600); err != nil {
		b.Fatal(err)
	}
	if err := os.Truncate(path, 16<<20); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if tail, err := sup.ReadLogFile("test", 4096); err != nil || len(tail) != 4096 {
			b.Fatalf("read %d bytes: %v", len(tail), err)
		}
	}
}

func TestListLeasesSkipsUnchangedInventory(t *testing.T) {
	sup, _, paths := newTestSupervisor(t, nil)
	if leases, err := sup.ListLeases(t.Context()); err != nil || len(leases) != 0 {
		t.Fatalf("empty inventory: %v, %v", leases, err)
	}
	if _, err := os.Stat(paths.EngineInventoryPath()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("listing leases created inventory: %v", err)
	}
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	live := store.ProcessLease{
		LeaseID: "live", WorkloadID: "test", PID: os.Getpid(), ProcStartTime: start,
		Endpoint: "127.0.0.1:1", State: "ready", CreatedAt: time.Now().UTC().Format(time.RFC3339),
	}
	if err := sup.store.EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, live)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(paths.EngineInventoryPath())
	if err != nil {
		t.Fatal(err)
	}
	// A second reader must not block a read-only poll.
	reader, err := store.LockShared(t.Context(), paths.LocksDir(), store.StoreEngineInventory)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	for range 2 {
		leases, err := sup.ListLeases(ctx)
		if err != nil || len(leases) != 1 || leases[0].LeaseID != live.LeaseID {
			t.Fatalf("live leases: %v, %v", leases, err)
		}
		after, err := os.Stat(paths.EngineInventoryPath())
		if err != nil || !os.SameFile(before, after) {
			t.Fatalf("unchanged inventory replaced: %v", err)
		}
	}
}

// TestListLeasesReconcilesStale verifies the ps reconciliation seam: a
// lease whose process is gone is pruned and the pruned document persisted.
func TestListLeasesReconcilesStale(t *testing.T) {
	sup, _, paths := newTestSupervisor(t, nil)
	// Plant a stale lease (PID guaranteed dead: a very old PID is never
	// reused this fast; the start-time check also guards recycling).
	stale := store.ProcessLease{
		LeaseID:       "stale-1",
		WorkloadID:    "stale",
		PID:           0x7FFFFFFF,
		ProcStartTime: 12345,
		Endpoint:      "127.0.0.1:1",
		State:         "ready",
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
	}
	mgr := store.NewManager(paths)
	if err := mgr.EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, stale)
		return nil
	}); err != nil {
		t.Fatalf("plant stale lease: %v", err)
	}

	leases, err := sup.ListLeases(context.Background())
	if err != nil {
		t.Fatalf("ListLeases: %v", err)
	}
	for _, lease := range leases {
		if lease.LeaseID == "stale-1" {
			t.Error("ListLeases returned the stale lease")
		}
	}
	// The reconciliation was persisted.
	doc, err := mgr.EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	for _, lease := range doc.Leases {
		if lease.LeaseID == "stale-1" {
			t.Error("stale lease survived reconciliation in the persisted document")
		}
	}
}

// TestShutdownAllStopsEveryHandle verifies the run/serve shutdown seam.
func TestShutdownAllStopsEveryHandle(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, nil)
	mustRegister(t, reg, helperAdapterFor("ready-after-ticks", "--ticks", "1"))

	var handles []adapters.ProcessHandle
	for i := 0; i < 3; i++ {
		h, err := sup.Start(context.Background(), helperWorkload(fmt.Sprintf("multi-%d", i)))
		if err != nil {
			t.Fatalf("Start %d: %v", i, err)
		}
		handles = append(handles, h)
	}
	if got := len(readLeases(t, paths)); got != 3 {
		t.Fatalf("leases = %d, want 3", got)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := sup.ShutdownAll(ctx); err != nil {
		t.Fatalf("ShutdownAll: %v", err)
	}
	for _, h := range handles {
		if got := h.State(); got != adapters.StateStopped {
			t.Errorf("handle %s state = %q, want stopped", h.ID(), got)
		}
		if store.ProcessAlive(h.PID()) {
			t.Errorf("handle %s child pid %d still alive", h.ID(), h.PID())
		}
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after ShutdownAll = %+v, want none", leases)
	}
}

// TestStopIdempotentAndConcurrent verifies Stop's idempotence and its
// behavior on an already-exited instance.
func TestStopIdempotentAndConcurrent(t *testing.T) {
	sup, reg, _ := newTestSupervisor(t, nil)
	mustRegister(t, reg, helperAdapterFor("ready-after-ticks", "--ticks", "1"))

	h, err := sup.Start(context.Background(), helperWorkload("idempotent"))
	if err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Concurrent Stop calls: exactly one initiates; all return nil.
	errCh := make(chan error, 4)
	for i := 0; i < 4; i++ {
		go func() { errCh <- h.Stop(context.Background()) }()
	}
	for i := 0; i < 4; i++ {
		if err := <-errCh; err != nil {
			t.Errorf("concurrent Stop: %v", err)
		}
	}
	// Repeated Stop on the exited instance is a no-op.
	for i := 0; i < 3; i++ {
		if err := h.Stop(context.Background()); err != nil {
			t.Errorf("Stop after exit #%d: %v", i, err)
		}
	}
	// Exactly one ExitResult was delivered.
	select {
	case <-h.Wait():
		select {
		case extra := <-h.Wait():
			t.Fatalf("Wait delivered a second ExitResult: %+v", extra)
		case <-time.After(200 * time.Millisecond):
		}
	default:
		t.Fatal("Wait delivered no ExitResult")
	}
}

func TestShutdownSignalsPreserveIndependentExits(t *testing.T) {
	for _, tc := range []struct {
		sent   shutdownSignals
		signal string
	}{
		{shutdownSignals{}, "SIGTERM"},           // already reaped
		{shutdownSignals{term: true}, "SIGKILL"}, // e.g. the OOM killer
		{shutdownSignals{term: true, kill: true}, "SIGSEGV"},
	} {
		if tc.sent.matches(exitOutcome{code: -1, signal: tc.signal}) {
			t.Errorf("treated %s as intentional after sending %+v", tc.signal, tc.sent)
		}
	}
}

// TestStartTimeoutAbortsCleanly verifies the startup deadline path: a child
// that never becomes ready is terminated, reaped and its lease removed when
// the startup timeout expires.
func TestStartTimeoutAbortsCleanly(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
		c.StartupTimeout = 700 * time.Millisecond
	})
	mustRegister(t, reg, helperAdapterFor("ready-after-ticks", "--ticks", "100000"))

	h, err := sup.Start(context.Background(), helperWorkload("timeout-loader"))
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned a handle despite the timeout")
	}
	if !errors.Is(err, ErrStartupTimeout) {
		t.Fatalf("Start error = %v, want ErrStartupTimeout", err)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after timeout abort = %+v, want none", leases)
	}
	if got := rec.states(); !equalStates(got, []adapters.InstanceState{adapters.StateStarting, adapters.StateStopping, adapters.StateStopped}) {
		t.Errorf("timed out startup: %v", got)
	}
}

// newRegistryWith returns a registry with the helper adapter registered.
func newRegistryWith(t *testing.T, helpers ...*helperAdapter) *adapters.Registry {
	t.Helper()
	reg := adapters.NewRegistry()
	if len(helpers) == 0 {
		helpers = []*helperAdapter{helperAdapterFor("ready-after-ticks", "--ticks", "1")}
	}
	for _, a := range helpers {
		if err := reg.Register(a); err != nil {
			t.Fatalf("register helper adapter: %v", err)
		}
	}
	return reg
}

// equalStates compares two state sequences.
func equalStates(a, b []adapters.InstanceState) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestHandleStopWaitsForReapDoneOnTerminalState(t *testing.T) {
	for _, state := range []adapters.InstanceState{adapters.StateStopped, adapters.StateCrashed} {
		t.Run(string(state), func(t *testing.T) {
			h := &Handle{
				instanceID: "inst-finalizing",
				state:      state,
				reapDone:   make(chan struct{}),
			}
			// Stop must wait for finalize() to finish lease/log cleanup instead
			// of returning early while reapDone is still open.
			shortCtx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
			defer cancel()
			if err := h.Stop(shortCtx); !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("Stop with open reapDone = %v, want context.DeadlineExceeded", err)
			}

			done := make(chan error, 1)
			go func() {
				done <- h.Stop(context.Background())
			}()
			select {
			case err := <-done:
				t.Fatalf("Stop returned early before reapDone closed: %v", err)
			case <-time.After(20 * time.Millisecond):
			}

			close(h.reapDone)
			select {
			case err := <-done:
				if err != nil {
					t.Fatalf("Stop after reapDone closed = %v, want nil", err)
				}
			case <-time.After(time.Second):
				t.Fatal("Stop did not return after reapDone closed")
			}

			// Once finalized, Stop remains idempotent even with a canceled context.
			canceledCtx, cancelNow := context.WithCancel(context.Background())
			cancelNow()
			if err := h.Stop(canceledCtx); err != nil {
				t.Fatalf("idempotent Stop after reapDone = %v, want nil", err)
			}
		})
	}
}
