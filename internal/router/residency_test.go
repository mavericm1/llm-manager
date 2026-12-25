package router

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestConfigDefaultsAndValidation(t *testing.T) {
	t.Parallel()
	cfg, err := Config{}.withDefaults()
	if err != nil {
		t.Fatalf("withDefaults: %v", err)
	}
	if cfg.MaxLoaded != 1 || cfg.MaxQueueDepth != DefaultMaxQueueDepth ||
		cfg.LoadTimeout != DefaultLoadTimeout || cfg.MinResidency != DefaultMinResidency ||
		cfg.IdleTTL != DefaultIdleTTL || cfg.ShutdownTimeout != DefaultShutdownTimeout ||
		cfg.MaxRequestBodyBytes != DefaultMaxRequestBodyBytes ||
		cfg.MaxConcurrentBodyBytes != DefaultMaxConcurrentBodyBytes {
		t.Errorf("unexpected defaults: %+v", cfg)
	}
	// Workstream 3E: any MaxLoaded >= 1 is supported (multi-model
	// reservation-backed residency); only negative values are rejected.
	multi, err := (Config{MaxLoaded: 2}).withDefaults()
	if err != nil {
		t.Errorf("MaxLoaded=2 rejected, want acceptance (3E multi-model): %v", err)
	}
	if multi.MaxLoaded != 2 {
		t.Errorf("MaxLoaded = %d, want 2", multi.MaxLoaded)
	}
	if _, err := (Config{MaxLoaded: -1}).withDefaults(); err == nil {
		t.Error("MaxLoaded=-1 accepted, want rejection")
	}
}

// inFlightOf reads the total in-flight refcount across all resident slots
// (test inspection).
func inFlightOf(t *testing.T, rt *Router) int {
	t.Helper()
	rt.sched.mu.Lock()
	defer rt.sched.mu.Unlock()
	return inFlightLocked(rt.sched)
}

func TestSingleFlightCoalescing(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 300 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "coalesce", Workload: newTestWorkload(t, "coalesce", "coalesce")}
	rt, _ := testRouter(t, Config{}, loader, entryA)

	const n = 5
	leases := make(chan *Lease, n)
	errs := make(chan error, n)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	for i := 0; i < n; i++ {
		go func() {
			lease, err := rt.sched.Acquire(ctx, entryA)
			if err != nil {
				errs <- err
				return
			}
			leases <- lease
		}()
	}

	endpoints := make(map[string]bool, n)
	collected := make([]*Lease, 0, n)
	for i := 0; i < n; i++ {
		select {
		case lease := <-leases:
			collected = append(collected, lease)
			endpoints[lease.Endpoint()] = true
		case err := <-errs:
			t.Fatalf("coalesced Acquire: %v", err)
		case <-time.After(10 * time.Second):
			t.Fatal("coalesced Acquire timed out")
		}
	}
	// N concurrent cold requests for the same key → EXACTLY one engine.
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want exactly 1 (single-flight coalescing)", got)
	}
	// All waiters share the same resident endpoint.
	if len(endpoints) != 1 {
		t.Errorf("distinct endpoints = %d, want 1: %v", len(endpoints), endpoints)
	}
	// Every waiter holds one in-flight reference.
	if got := inFlightOf(t, rt); got != n {
		t.Errorf("inFlight = %d, want %d", got, n)
	}
	for _, lease := range collected {
		lease.Release()
	}
	// Releasing everything drops in-flight back to 0.
	deadline := time.After(2 * time.Second)
	for inFlightOf(t, rt) != 0 {
		select {
		case <-deadline:
			t.Fatalf("inFlight = %d after all releases, want 0", inFlightOf(t, rt))
		case <-time.After(10 * time.Millisecond):
		}
	}
}

func TestWaiterDisconnectKeepsSharedLoad(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 500 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "hygiene", Workload: newTestWorkload(t, "hygiene", "hygiene")}
	rt, _ := testRouter(t, Config{LoadTimeout: 15 * time.Second}, loader, entryA)

	const n = 5
	leases := make(chan *Lease, n)
	errs := make(chan error, n)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	for i := 0; i < n; i++ {
		wctx, wcancel := context.WithCancel(ctx)
		go func() {
			defer wcancel()
			lease, err := rt.sched.Acquire(wctx, entryA)
			if err != nil {
				errs <- err
				return
			}
			leases <- lease
		}()
		if i == 0 {
			// Disconnect the first waiter mid-load.
			go func() {
				time.Sleep(120 * time.Millisecond)
				wcancel()
			}()
		}
	}

	// The remaining n-1 waiters all receive the shared load outcome...
	gotLeases := 0
	dropped := 0
	for gotLeases < n-1 {
		select {
		case <-leases:
			gotLeases++
		case err := <-errs:
			if errors.Is(err, context.Canceled) && dropped == 0 {
				dropped++ // the deliberately disconnected waiter
				continue
			}
			t.Fatalf("unexpected waiter error: %v", err)
		case <-time.After(10 * time.Second):
			t.Fatalf("only %d/%d waiters got a lease", gotLeases, n-1)
		}
	}
	if dropped != 1 {
		t.Fatalf("dropped waiters = %d, want 1", dropped)
	}
	// The disconnect did NOT cancel the shared load: exactly one engine,
	// serving the other four waiters.
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1", got)
	}
	if got := inFlightOf(t, rt); got != n-1 {
		t.Errorf("inFlight = %d, want %d", got, n-1)
	}
}

func TestAllWaitersLeavingCancelsLoad(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 5 * time.Second})
	entryA := CatalogEntry{PublicID: "cancel-all", Workload: newTestWorkload(t, "cancel-all", "cancel-all")}
	rt, _ := testRouter(t, Config{
		LoadTimeout:     15 * time.Second,
		OrphanLoadGrace: 100 * time.Millisecond,
	}, loader, entryA)

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := rt.sched.Acquire(ctx, entryA)
		errCh <- err
	}()

	// Disconnect the ONLY waiter shortly after the load starts.
	time.Sleep(120 * time.Millisecond)
	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Acquire error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Acquire did not return after disconnect")
	}

	// After OrphanLoadGrace expires with no retry, the shared load must be
	// canceled cleanly: the loader's Start observes the cancellation instead
	// of leaking forever.
	deadline := time.After(3 * time.Second)
	for loader.lastErr() == nil {
		select {
		case <-deadline:
			t.Fatal("loader Start was not canceled after OrphanLoadGrace elapsed")
		case <-time.After(10 * time.Millisecond):
		}
	}
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1", got)
	}

	// A fresh router/request afterwards cold-starts a new engine cleanly.
	fastLoader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 10 * time.Millisecond})
	rt2, _ := testRouter(t, Config{LoadTimeout: 5 * time.Second}, fastLoader, entryA)
	lease, err := rt2.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("fresh Acquire after cancellation: %v", err)
	}
	lease.Release()
}

// TestOrphanLoadGraceCoalescesRetry verifies that when a lone cold-load
// waiter times out or disconnects and the client retries within
// OrphanLoadGrace, the retry joins the ALREADY-LOADING engine instead of
// killing it and spawning a second process from scratch.
func TestOrphanLoadGraceCoalescesRetry(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 400 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "retry-coalesce", Workload: newTestWorkload(t, "retry-coalesce", "retry-coalesce")}
	rt, _ := testRouter(t, Config{
		LoadTimeout:     15 * time.Second,
		OrphanLoadGrace: 5 * time.Second,
	}, loader, entryA)

	// Waiter 1 starts the load, then disconnects after 100ms.
	ctx1, cancel1 := context.WithCancel(context.Background())
	err1 := make(chan error, 1)
	go func() {
		_, err := rt.sched.Acquire(ctx1, entryA)
		err1 <- err
	}()
	time.Sleep(100 * time.Millisecond)
	cancel1()
	if err := <-err1; !errors.Is(err, context.Canceled) {
		t.Fatalf("waiter 1 err = %v, want context.Canceled", err)
	}

	// Waiter 2 retries 50ms later while the load is still in flight.
	time.Sleep(50 * time.Millisecond)
	lease, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("waiter 2 Acquire: %v", err)
	}
	lease.Release()

	// Exactly ONE engine start: the retry coalesced onto the in-flight load.
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1 (orphan load must not restart on retry)", got)
	}
}

// TestOrphanLoadGraceInstallsReadyOnFinish verifies that if an orphaned
// load finishes during OrphanLoadGrace before any retry arrives, it
// installs as a ready resident (governed by IdleTTL) so the next retry hits
// the instant ready fast path.
func TestOrphanLoadGraceInstallsReadyOnFinish(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 200 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "warm-finish", Workload: newTestWorkload(t, "warm-finish", "warm-finish")}
	rt, _ := testRouter(t, Config{
		LoadTimeout:     15 * time.Second,
		OrphanLoadGrace: 5 * time.Second,
		IdleTTL:         5 * time.Second,
	}, loader, entryA)

	ctx1, cancel1 := context.WithCancel(context.Background())
	err1 := make(chan error, 1)
	go func() {
		_, err := rt.sched.Acquire(ctx1, entryA)
		err1 <- err
	}()
	time.Sleep(60 * time.Millisecond)
	cancel1()
	if err := <-err1; !errors.Is(err, context.Canceled) {
		t.Fatalf("waiter 1 err = %v, want context.Canceled", err)
	}

	// Wait for the engine to finish loading while orphaned.
	time.Sleep(250 * time.Millisecond)

	// Retry arrives after readiness: instant hit on the single started engine.
	lease, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("retry Acquire after warm finish: %v", err)
	}
	lease.Release()
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1", got)
	}
}

// TestOrphanLoadCancelledWhenCompetingModelArrives verifies that an
// orphaned loading group yields immediately (without waiting for
// OrphanLoadGrace) when a DIFFERENT model's waiter needs the slot.
func TestOrphanLoadCancelledWhenCompetingModelArrives(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 5 * time.Second})
	entryA := CatalogEntry{PublicID: "orphan-a", Workload: newTestWorkload(t, "orphan-a", "orphan-a")}
	entryB := CatalogEntry{PublicID: "winner-b", Workload: newTestWorkload(t, "winner-b", "winner-b")}
	rt, _ := testRouter(t, Config{
		MaxLoaded:       1,
		LoadTimeout:     15 * time.Second,
		OrphanLoadGrace: 30 * time.Second,
	}, loader, entryA, entryB)

	// Waiter for A starts the slow load, then disconnects.
	ctxA, cancelA := context.WithCancel(context.Background())
	errA := make(chan error, 1)
	go func() {
		_, err := rt.sched.Acquire(ctxA, entryA)
		errA <- err
	}()
	time.Sleep(100 * time.Millisecond)
	cancelA()
	if err := <-errA; !errors.Is(err, context.Canceled) {
		t.Fatalf("waiter A err = %v, want context.Canceled", err)
	}

	// Competing waiter for B arrives: A's orphaned load must cancel
	// immediately instead of waiting 30s.
	ctxB, cancelB := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancelB()
	go func() {
		_, _ = rt.sched.Acquire(ctxB, entryB)
	}()

	deadline := time.After(2 * time.Second)
	for loader.lastErr() == nil {
		select {
		case <-deadline:
			t.Fatal("orphaned load A was not canceled promptly when competing model B arrived")
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// inFlightLocked sums the in-flight counts across all resident slots; caller
// holds mu.
func inFlightLocked(s *scheduler) int {
	total := 0
	for _, slot := range s.slots {
		total += slot.inFlight
	}
	return total
}

// waitStarted blocks until the gate loader's Start was invoked.
func (g *gateLoader) waitStarted(t *testing.T) {
	t.Helper()
	deadline := time.After(5 * time.Second)
	for {
		if g.startCount() > 0 {
			return
		}
		select {
		case <-deadline:
			t.Fatal("gate loader Start was never invoked")
		case <-time.After(5 * time.Millisecond):
		}
	}
}

func TestEvictionProtectionFairnessAndNonOverlappingSwitch(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 60 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "model-a", Workload: newTestWorkload(t, "model-a", "model-a")}
	entryB := CatalogEntry{PublicID: "model-b", Workload: newTestWorkload(t, "model-b", "model-b")}
	rt, _ := testRouter(t, Config{
		MinResidency: 120 * time.Millisecond,
		IdleTTL:      30 * time.Second, // no idle interference during the test
		LoadTimeout:  20 * time.Second,
	}, loader, entryA, entryB)

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	// 1. Load model A and hold a long "stream" (in-flight reference).
	leaseA, err := rt.sched.Acquire(ctx, entryA)
	if err != nil {
		t.Fatalf("Acquire A: %v", err)
	}
	hA := loader.handle(0)
	if hA == nil {
		t.Fatal("no handle recorded for A")
	}

	// 2. A waiting request for model B.
	bDone := make(chan *Lease, 1)
	bErr := make(chan error, 1)
	go func() {
		lease, err := rt.sched.Acquire(ctx, entryB)
		if err != nil {
			bErr <- err
			return
		}
		bDone <- lease
	}()

	// 3. MinResidency elapses → A drains (B waits), but A must NOT be
	//    killed while its in-flight stream lives.
	time.Sleep(350 * time.Millisecond)
	if hA.State() != adapters.StateReady {
		t.Errorf("handle A state = %q while its stream is in flight, want ready (no eviction!)", hA.State())
	}
	select {
	case <-bDone:
		t.Fatal("B was admitted while A's stream was still in flight")
	case <-time.After(100 * time.Millisecond):
	}

	// 4. A fresh request for A while A drains must queue behind B (no
	//    fast-path admission for a draining resident).
	a2Done := make(chan *Lease, 1)
	a2Err := make(chan error, 1)
	go func() {
		lease, err := rt.sched.Acquire(ctx, entryA)
		if err != nil {
			a2Err <- err
			return
		}
		a2Done <- lease
	}()
	time.Sleep(120 * time.Millisecond)
	select {
	case <-a2Done:
		t.Fatal("new request for draining A was admitted instead of queueing behind B")
	case <-time.After(50 * time.Millisecond):
	}

	// 5. End the stream on A: the drain completes, A fully stops, then B
	//    loads (slot reserved through shutdown — no overlap).
	leaseA.Release()
	select {
	case lease := <-bDone:
		hB := loader.handle(1)
		if hB == nil {
			t.Fatal("no handle recorded for B")
		}
		if hA.State() != adapters.StateStopped {
			t.Errorf("handle A state = %q when B became ready, want stopped (non-overlapping switch)", hA.State())
		}
		// 6. B's lease releases; after MinResidency the queued A request
		//    (behind B) is served by a FRESH engine.
		lease.Release()
		select {
		case lease2 := <-a2Done:
			hA2 := loader.handle(2)
			if hA2 == nil {
				t.Fatal("no handle recorded for A#2")
			}
			if hA2 == hA {
				t.Error("A#2 reused the old handle")
			}
			if hB.State() != adapters.StateStopped {
				t.Errorf("handle B state = %q when A#2 became ready, want stopped", hB.State())
			}
			if got := loader.startCount(); got != 3 {
				t.Errorf("loader starts = %d, want 3 (A, B, A#2)", got)
			}
			lease2.Release()
		case err := <-a2Err:
			t.Fatalf("queued A request failed: %v", err)
		case <-time.After(15 * time.Second):
			t.Fatal("queued A request was never served after B")
		}
	case err := <-bErr:
		t.Fatalf("B Acquire failed: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("B was never admitted after A's stream ended")
	}
}

func TestIdleTTLUnload(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 20 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "ttl", Workload: newTestWorkload(t, "ttl", "ttl"), Provisioned: true}
	rt, _ := testRouter(t, Config{IdleTTL: 100 * time.Millisecond, LoadTimeout: 5 * time.Second}, loader, entryA)

	lease, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	h := loader.handle(0)
	lease.Release()

	// The idle resident unloads automatically; the status turns
	// "unloaded" afterwards.
	deadline := time.After(5 * time.Second)
	for rt.sched.statusFor(entryA) != StatusUnloaded {
		select {
		case <-deadline:
			t.Fatalf("resident was not unloaded after IdleTTL (status %q)", rt.sched.statusFor(entryA))
		case <-time.After(10 * time.Millisecond):
		}
	}
	// The stop is asynchronous (statusFor reports "unloaded" while the
	// slot is stopping) — wait for the handle's terminal state.
	waitHandleState(t, h, adapters.StateStopped, 3*time.Second)
}

func TestCrashRecovery(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 20 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "crashy", Workload: newTestWorkload(t, "crashy", "crashy"), Provisioned: true}
	rt, _ := testRouter(t, Config{IdleTTL: 30 * time.Second, LoadTimeout: 5 * time.Second}, loader, entryA)

	lease, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	h1 := loader.handle(0)
	lease.Release()

	// Inject an unexpected crash on the resident.
	h1.InjectCrash()

	// The status reflects "failed".
	deadline := time.After(3 * time.Second)
	for rt.sched.statusFor(entryA) != StatusFailed {
		select {
		case <-deadline:
			t.Fatalf("status = %q after crash, want failed", rt.sched.statusFor(entryA))
		case <-time.After(10 * time.Millisecond):
		}
	}

	// The next request cleanly cold-starts a fresh engine.
	lease2, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("Acquire after crash: %v", err)
	}
	h2 := loader.handle(1)
	if h2 == nil || h2 == h1 {
		t.Fatal("crash recovery did not start a fresh engine")
	}
	if h2.State() != adapters.StateReady {
		t.Errorf("fresh handle state = %q, want ready", h2.State())
	}
	if got := loader.startCount(); got != 2 {
		t.Errorf("loader starts = %d, want 2", got)
	}
	lease2.Release()
}

func TestCloseStopsResidentAndRejectsWaiters(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 20 * time.Millisecond})
	entryA := CatalogEntry{PublicID: "closable", Workload: newTestWorkload(t, "closable", "closable")}
	rt, _ := testRouter(t, Config{IdleTTL: 30 * time.Second}, loader, entryA)

	lease, err := rt.sched.Acquire(context.Background(), entryA)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	h := loader.handle(0)
	lease.Release()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := rt.sched.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if h.State() != adapters.StateStopped {
		t.Errorf("handle state after Close = %q, want stopped", h.State())
	}
	if _, err := rt.sched.Acquire(context.Background(), entryA); !errors.Is(err, ErrRouterClosed) {
		t.Errorf("Acquire after Close = %v, want ErrRouterClosed", err)
	}
	// Close is idempotent.
	if err := rt.sched.Close(ctx); err != nil {
		t.Errorf("second Close: %v", err)
	}
}

func TestLoadFailureSurfacesToWaiter(t *testing.T) {
	t.Parallel()
	boom := errors.New("injected spawn failure")
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartErr: boom})
	entryA := CatalogEntry{PublicID: "doomed", Workload: newTestWorkload(t, "doomed", "doomed"), Provisioned: true}
	rt, _ := testRouter(t, Config{LoadTimeout: 5 * time.Second}, loader, entryA)

	_, err := rt.sched.Acquire(context.Background(), entryA)
	if err == nil {
		t.Fatal("Acquire with failing loader = nil error, want failure")
	}
	if !errors.Is(err, boom) {
		t.Errorf("Acquire error = %v, want it to wrap %v", err, boom)
	}
	if got := rt.sched.statusFor(entryA); got != StatusFailed {
		t.Errorf("status after failed load = %q, want failed", got)
	}
}

func acquireAsync(t *testing.T, rt *Router, entry CatalogEntry, autoload bool) <-chan waiterResult {
	ctx := t.Context()
	ch := make(chan waiterResult, 1)
	go func() {
		lease, err := rt.sched.acquire(ctx, entry, autoload)
		ch <- waiterResult{lease: lease, err: err}
	}()
	return ch
}

func awaitLease(t *testing.T, ch <-chan waiterResult) *Lease {
	t.Helper()
	select {
	case result := <-ch:
		if result.err != nil {
			t.Fatal(result.err)
		}
		return result.lease
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for admission")
		return nil
	}
}

func TestParallelSlotsColdQueue(t *testing.T) {
	entry := nativeEntry(t, "demo", 0)
	entry.Workload.Options.ParallelSlots = 2
	gate, _ := newGateLoader(t)
	rt, _ := testRouter(t, Config{}, gate, entry)
	var requests []<-chan waiterResult
	for i := 1; i <= 3; i++ {
		requests = append(requests, acquireAsync(t, rt, entry, true))
		waitMetrics(t, rt, "cold waiter", func(s MetricsSnapshot) bool { return s.QueuedWaiters == i })
	}
	gate.open()
	first := awaitLease(t, requests[0])
	defer first.Release()
	second := awaitLease(t, requests[1])
	defer second.Release()
	if s := rt.MetricsSnapshot(); s.QueuedWaiters != 1 || s.InFlightRequests != 2 {
		t.Fatalf("queued=%d active=%d", s.QueuedWaiters, s.InFlightRequests)
	}
	first.Release()
	awaitLease(t, requests[2]).Release()
	if gate.startCount() != 1 {
		t.Fatal("expected one shared load")
	}
}

func TestParallelSlotQueueDrain(t *testing.T) {
	a, b := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0)
	a.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{MinResidency: time.Millisecond}, loader, a, b)
	first := awaitLease(t, acquireAsync(t, rt, a, true))
	defer first.Release()
	next := acquireAsync(t, rt, a, true)
	residentOnly := acquireAsync(t, rt, a, false)
	waitMetrics(t, rt, "two slot waiters", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })
	other := acquireAsync(t, rt, b, true)
	waitMetrics(t, rt, "competing model", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 3 })
	first.Release()
	awaitLease(t, other).Release()
	select {
	case result := <-residentOnly:
		if result.err != errNotLoaded {
			t.Fatalf("autoload disabled: got %v", result.err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("resident-only waiter stuck after eviction")
	}
	awaitLease(t, next).Release()
}
