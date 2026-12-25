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
		lease, err := rt.sched.acquire(ctx, entry, admissionOptions{noAutoload: !autoload})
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

func awaitErr(t *testing.T, ch <-chan waiterResult, want error) {
	t.Helper()
	select {
	case result := <-ch:
		if result.lease != nil {
			result.lease.Release()
			t.Fatalf("got unexpected lease, want error %v", want)
		}
		if !errors.Is(result.err, want) {
			t.Fatalf("got error %v, want %v", result.err, want)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for error %v", want)
	}
}

func backdateReadyAt(t *testing.T, rt *Router, entry CatalogEntry, age time.Duration) {
	t.Helper()
	key := entry.Workload.ResidencyKey()
	rt.sched.mu.Lock()
	slot := rt.sched.slots[key]
	if slot == nil {
		rt.sched.mu.Unlock()
		t.Fatalf("slot %q not found", key)
	}
	slot.readyAt = time.Now().Add(-age)
	rt.sched.mu.Unlock()
}

func TestParallelSlotQueueDrain(t *testing.T) {
	a, b := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0)
	a.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{MinResidency: time.Hour}, loader, a, b)
	first := awaitLease(t, acquireAsync(t, rt, a, true))
	defer first.Release()
	hA := loader.handle(0)
	backdateReadyAt(t, rt, a, 2*time.Hour)

	next := acquireAsync(t, rt, a, true)
	residentOnly := acquireAsync(t, rt, a, false)
	waitMetrics(t, rt, "two slot waiters", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })

	// Competing model B marks A draining immediately; noAutoload must fail
	// at drain start without waiting for A's active stream or process exit.
	other := acquireAsync(t, rt, b, true)
	awaitErr(t, residentOnly, errNotLoaded)
	if hA.State() != adapters.StateReady {
		t.Fatalf("handle A state = %q while active lease held, want ready", hA.State())
	}
	waitMetrics(t, rt, "competing and autoload waiters", func(s MetricsSnapshot) bool {
		return s.InFlightRequests == 1 && s.QueuedWaiters == 2
	})

	first.Release()
	leaseB := awaitLease(t, other)
	if leaseB.handle != loader.handle(1) {
		t.Fatalf("expected B on handle 1, got %v", leaseB.handle)
	}
	backdateReadyAt(t, rt, b, 2*time.Hour)
	leaseB.Release()

	leaseA2 := awaitLease(t, next)
	defer leaseA2.Release()
	if leaseA2.handle != loader.handle(2) {
		t.Fatalf("expected A reload on handle 2, got %v", leaseA2.handle)
	}
}

func TestParallelSlotQueueUnexpectedExitFailsNoAutoload(t *testing.T) {
	t.Run("mixed_waiters", func(t *testing.T) {
		a := nativeEntry(t, "crash-a", 0)
		a.Workload.Options.ParallelSlots = 1
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{IdleTTL: 30 * time.Second}, loader, a)

		first := awaitLease(t, acquireAsync(t, rt, a, true))
		defer first.Release()
		h1 := loader.handle(0)

		next := acquireAsync(t, rt, a, true)
		residentOnly := acquireAsync(t, rt, a, false)
		waitMetrics(t, rt, "two slot waiters", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })

		h1.InjectCrash()
		awaitErr(t, residentOnly, errNotLoaded)

		lease2 := awaitLease(t, next)
		defer lease2.Release()
		if lease2.handle == h1 || loader.startCount() != 2 {
			t.Fatalf("expected fresh load after crash: starts=%d sameHandle=%v", loader.startCount(), lease2.handle == h1)
		}
	})

	t.Run("no_autoload_only_does_not_reload", func(t *testing.T) {
		a := nativeEntry(t, "crash-noauto", 0)
		a.Workload.Options.ParallelSlots = 1
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{IdleTTL: 30 * time.Second}, loader, a)

		first := awaitLease(t, acquireAsync(t, rt, a, true))
		defer first.Release()
		h1 := loader.handle(0)

		residentOnly := acquireAsync(t, rt, a, false)
		waitMetrics(t, rt, "resident-only waiter", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })

		h1.InjectCrash()
		awaitErr(t, residentOnly, errNotLoaded)
		waitMetrics(t, rt, "empty queue", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 0 })
		if got := loader.startCount(); got != 1 {
			t.Fatalf("starts = %d, want 1 (no reload for noAutoload waiter)", got)
		}
	})
}

func TestFailNoAutoloadClearsPointersAndSkipsDoneWaiters(t *testing.T) {
	a := nativeEntry(t, "ptr-clear", 0)
	a.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{}, loader, a)
	key := a.Workload.ResidencyKey()

	rt.sched.mu.Lock()
	g := rt.sched.newGroup(a, key)
	rt.sched.groupByKey[key] = g
	rt.sched.groups = append(rt.sched.groups, g)

	// Already-full buffered channel on a done noAutoload waiter: if
	// failNoAutoloadLocked attempted a second send it would deadlock.
	doneNoAutoCh := make(chan waiterResult, 1)
	doneNoAutoCh <- waiterResult{err: context.Canceled}
	doneNoAuto := &waiter{group: g, noAutoload: true, resultCh: doneNoAutoCh, done: true}
	liveAuto := &waiter{group: g, noAutoload: false, resultCh: make(chan waiterResult, 1)}
	liveNoAuto := &waiter{group: g, noAutoload: true, resultCh: make(chan waiterResult, 1)}
	doneAuto := &waiter{group: g, noAutoload: false, resultCh: make(chan waiterResult, 1), done: true}

	backing := []*waiter{doneNoAuto, liveAuto, liveNoAuto, doneAuto}
	g.waiters = backing

	rt.sched.failNoAutoloadLocked(key)
	remaining := g.waiters
	rt.sched.mu.Unlock()

	if len(remaining) != 1 || remaining[0] != liveAuto {
		t.Fatalf("remaining waiters = %v, want only liveAuto", remaining)
	}
	for i := len(remaining); i < len(backing); i++ {
		if backing[i] != nil {
			t.Fatalf("truncated backing[%d] = %v, want nil", i, backing[i])
		}
	}
	if !liveNoAuto.done {
		t.Fatal("liveNoAuto.done = false, want true")
	}
	awaitErr(t, liveNoAuto.resultCh, errNotLoaded)
}

func TestMinResidencyRaceGivesCompetingModelPriority(t *testing.T) {
	t.Run("idle_eviction_on_release_before_repump", func(t *testing.T) {
		a, b := nativeEntry(t, "race-a", 0), nativeEntry(t, "race-b", 0)
		a.Workload.Options.ParallelSlots = 1
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{MaxLoaded: 1, MinResidency: time.Hour}, loader, a, b)

		first := awaitLease(t, acquireAsync(t, rt, a, true))
		hA := loader.handle(0)

		queuedA := acquireAsync(t, rt, a, true)
		residentOnly := acquireAsync(t, rt, a, false)
		waitMetrics(t, rt, "queued A waiters", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })

		// B arrives while A is still within MinResidency, so A does not drain
		// yet and the delayed repump timer is armed ~1h in the future.
		otherB := acquireAsync(t, rt, b, true)
		waitMetrics(t, rt, "B queued", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 3 })

		rt.sched.mu.Lock()
		slotA := rt.sched.slots[a.Workload.ResidencyKey()]
		if slotA == nil || slotA.draining {
			rt.sched.mu.Unlock()
			t.Fatalf("slot A should not be draining before MinResidency elapses")
		}
		slotA.readyAt = time.Now().Add(-2 * time.Hour)
		rt.sched.mu.Unlock()

		// Release A BEFORE the repump timer fires: B must win priority and A's
		// queued waiters must NOT jump ahead or reload A before B.
		first.Release()
		awaitErr(t, residentOnly, errNotLoaded)

		leaseB := awaitLease(t, otherB)
		if hA.State() != adapters.StateStopped {
			t.Fatalf("handle A state = %q when B admitted, want stopped", hA.State())
		}
		if leaseB.handle != loader.handle(1) {
			t.Fatalf("expected B as 2nd load, got handle %v (starts=%d)", leaseB.handle, loader.startCount())
		}
		select {
		case res := <-queuedA:
			if res.lease != nil {
				res.lease.Release()
			}
			t.Fatalf("queued A jumped ahead of B: %+v", res)
		default:
		}

		backdateReadyAt(t, rt, b, 2*time.Hour)
		leaseB.Release()

		leaseA2 := awaitLease(t, queuedA)
		defer leaseA2.Release()
		if leaseA2.handle != loader.handle(2) || loader.startCount() != 3 {
			t.Fatalf("expected A reload as 3rd load: starts=%d", loader.startCount())
		}
	})

	t.Run("partial_release_drains_instead_of_admitting_queued_A", func(t *testing.T) {
		a, b := nativeEntry(t, "part-a", 0), nativeEntry(t, "part-b", 0)
		a.Workload.Options.ParallelSlots = 2
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{MaxLoaded: 1, MinResidency: time.Hour}, loader, a, b)

		first := awaitLease(t, acquireAsync(t, rt, a, true))
		second := awaitLease(t, acquireAsync(t, rt, a, true))
		defer second.Release()

		queuedA := acquireAsync(t, rt, a, true)
		residentOnly := acquireAsync(t, rt, a, false)
		waitMetrics(t, rt, "queued A waiters", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })

		otherB := acquireAsync(t, rt, b, true)
		waitMetrics(t, rt, "B queued", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 3 })

		backdateReadyAt(t, rt, a, 2*time.Hour)

		// Releasing one of two active leases races ahead of repump: A must
		// enter draining (failing noAutoload immediately) instead of admitting
		// queuedA into the freed slot.
		first.Release()
		awaitErr(t, residentOnly, errNotLoaded)

		rt.sched.mu.Lock()
		slotA := rt.sched.slots[a.Workload.ResidencyKey()]
		draining := slotA != nil && slotA.draining && slotA.inFlight == 1
		rt.sched.mu.Unlock()
		if !draining {
			t.Fatal("expected slot A draining with 1 in-flight request")
		}
		select {
		case res := <-queuedA:
			if res.lease != nil {
				res.lease.Release()
			}
			t.Fatalf("queued A jumped into freed parallel slot: %+v", res)
		default:
		}

		second.Release()
		leaseB := awaitLease(t, otherB)
		if leaseB.handle != loader.handle(1) {
			t.Fatalf("expected B on handle 1, got %v", leaseB.handle)
		}
		backdateReadyAt(t, rt, b, 2*time.Hour)
		leaseB.Release()

		leaseA2 := awaitLease(t, queuedA)
		defer leaseA2.Release()
		if leaseA2.handle != loader.handle(2) {
			t.Fatalf("expected A reload on handle 2, got %v", leaseA2.handle)
		}
	})

	t.Run("fresh_request_cannot_jump_ahead_while_active", func(t *testing.T) {
		a, b := nativeEntry(t, "fresh-act-a", 0), nativeEntry(t, "fresh-act-b", 0)
		a.Workload.Options.ParallelSlots = 2
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{MaxLoaded: 1, MinResidency: time.Hour}, loader, a, b)

		first := awaitLease(t, acquireAsync(t, rt, a, true))
		otherB := acquireAsync(t, rt, b, true)
		waitMetrics(t, rt, "B queued", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })

		backdateReadyAt(t, rt, a, 2*time.Hour)

		// Even though slot A has a spare parallel slot, MinResidency elapsed
		// while B is waiting: a fresh noAutoload request must fail errNotLoaded
		// and a fresh autoload request must queue behind B.
		if _, err := rt.sched.acquire(t.Context(), a, admissionOptions{noAutoload: true}); !errors.Is(err, errNotLoaded) {
			t.Fatalf("fresh noAutoload acquire = %v, want errNotLoaded", err)
		}
		freshA := acquireAsync(t, rt, a, true)
		waitMetrics(t, rt, "fresh A queued behind B", func(s MetricsSnapshot) bool {
			return s.InFlightRequests == 1 && s.QueuedWaiters == 2
		})

		first.Release()
		leaseB := awaitLease(t, otherB)
		if leaseB.handle != loader.handle(1) {
			t.Fatalf("expected B on handle 1, got %v", leaseB.handle)
		}
		backdateReadyAt(t, rt, b, 2*time.Hour)
		leaseB.Release()

		leaseA2 := awaitLease(t, freshA)
		defer leaseA2.Release()
		if leaseA2.handle != loader.handle(2) {
			t.Fatalf("expected A reload on handle 2, got %v", leaseA2.handle)
		}
	})

	t.Run("fresh_request_cannot_jump_ahead_when_idle", func(t *testing.T) {
		a, b := nativeEntry(t, "fresh-idle-a", 0), nativeEntry(t, "fresh-idle-b", 0)
		a.Workload.Options.ParallelSlots = 1
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		rt, _ := testRouter(t, Config{MaxLoaded: 1, MinResidency: time.Hour}, loader, a, b)

		awaitLease(t, acquireAsync(t, rt, a, true)).Release()
		otherB := acquireAsync(t, rt, b, true)
		waitMetrics(t, rt, "B queued", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })

		backdateReadyAt(t, rt, a, 2*time.Hour)

		// Fresh request for idle A arrives before repump: must trigger idle
		// eviction for B and queue behind B rather than taking the fast path.
		freshA := acquireAsync(t, rt, a, true)
		leaseB := awaitLease(t, otherB)
		if leaseB.handle != loader.handle(1) {
			t.Fatalf("expected B on handle 1, got %v", leaseB.handle)
		}
		select {
		case res := <-freshA:
			if res.lease != nil {
				res.lease.Release()
			}
			t.Fatalf("fresh A jumped ahead of B: %+v", res)
		default:
		}

		backdateReadyAt(t, rt, b, 2*time.Hour)
		leaseB.Release()

		leaseA2 := awaitLease(t, freshA)
		defer leaseA2.Release()
		if leaseA2.handle != loader.handle(2) {
			t.Fatalf("expected A reload on handle 2, got %v", leaseA2.handle)
		}
	})
}

func TestMultiResidencyNoDrainWithoutPressure(t *testing.T) {
	a, b := nativeEntry(t, "multi-a", 0), nativeEntry(t, "multi-b", 0)
	a.Workload.Options.ParallelSlots = 1
	b.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{MaxLoaded: 2, MinResidency: time.Hour}, loader, a, b)

	firstA := awaitLease(t, acquireAsync(t, rt, a, true))
	hA := loader.handle(0)
	backdateReadyAt(t, rt, a, 2*time.Hour)

	secondA := acquireAsync(t, rt, a, true)
	waitMetrics(t, rt, "queued second A", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })

	// B fits in the second resident slot with zero eviction pressure.
	leaseB := awaitLease(t, acquireAsync(t, rt, b, true))
	defer leaseB.Release()

	// Releasing firstA must admit secondA on the SAME warm handle without
	// draining slot A.
	firstA.Release()
	leaseA2 := awaitLease(t, secondA)
	if leaseA2.handle != hA {
		t.Fatalf("second A did not reuse warm handle A")
	}
	if hA.State() != adapters.StateReady {
		t.Fatalf("handle A state = %q, want ready", hA.State())
	}
	leaseA2.Release()

	// A fresh request for A (still past MinResidency, while B is resident)
	// also reuses handle A with no spurious drain.
	leaseA3 := awaitLease(t, acquireAsync(t, rt, a, true))
	defer leaseA3.Release()
	if leaseA3.handle != hA || loader.startCount() != 2 {
		t.Fatalf("expected reuse of A without extra loads: sameHandle=%v starts=%d", leaseA3.handle == hA, loader.startCount())
	}
}

func TestResidentSlotReadyAndCapacityGuards(t *testing.T) {
	t.Parallel()
	var nilSlot *residentSlot
	if nilSlot.isReady() {
		t.Fatal("nil slot reported ready")
	}
	for _, tc := range []struct {
		name     string
		state    slotState
		draining bool
		want     bool
	}{
		{"loading", slotLoading, false, false},
		{"ready", slotReady, false, true},
		{"ready_draining", slotReady, true, false},
		{"stopping", slotStopping, false, false},
	} {
		sl := &residentSlot{state: tc.state, draining: tc.draining}
		if got := sl.isReady(); got != tc.want {
			t.Errorf("%s: isReady() = %v, want %v", tc.name, got, tc.want)
		}
	}
	for _, tc := range []struct {
		name     string
		limit    int
		inFlight int
		want     bool
	}{
		{"negative_unbounded", -1, 5, true},
		{"zero_unbounded", 0, 5, true},
		{"below_limit", 2, 1, true},
		{"at_limit", 2, 2, false},
		{"above_limit", 1, 2, false},
	} {
		sl := &residentSlot{inFlight: tc.inFlight}
		sl.workload.Options.ParallelSlots = tc.limit
		if got := sl.hasCapacity(); got != tc.want {
			t.Errorf("%s: hasCapacity() = %v, want %v", tc.name, got, tc.want)
		}
	}
}
