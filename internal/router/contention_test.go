package router

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Workstream 3G: the Phase-3 mixed-engine contention, recovery and
// multi-GPU stress suite (ARCHITECTURE.md §11 Phase 3 exit: "mixed workloads
// can coexist, drain and recover without double-booking reservations or
// evicting live streams").
//
// Everything here runs HERMETICALLY (fake loader + fake engine servers over
// loopback only): the suite executes inside the Nix check sandbox and under
// -race with zero external dependencies. The real two-engine proof lives in
// tests/acceptance/p3_contention_test.go.

// fixedEstimate builds an explicit advisory memory estimate pinning the
// placement arithmetic exactly (TotalBytes is what must fit).
func fixedEstimate(total uint64) *hwdetect.MemoryEstimate {
	return &hwdetect.MemoryEstimate{
		WeightsBytes: total,
		TotalBytes:   total,
		Certainty:    hwdetect.CertaintyEstimated,
	}
}

// chaosWorkload builds a chaos-suite workload: the fake engine serves any
// valid workload, while the adapter name and backend drive the real 3F
// placement translation (llama-server / ik-llama-server / mistralrs).
func chaosWorkload(t *testing.T, id, adapterName, backend string, weights uint64) adapters.Workload {
	t.Helper()
	w := newTestWorkload(t, id, id)
	w.Engine.Adapter = adapterName
	w.Engine.Backend = backend
	if len(w.Members) > 0 {
		w.Members[0].Size = int64(weights)
	}
	return w
}

// errCodeOf extracts the OpenAI error envelope code from a body without
// failing the test (safe for worker goroutines).
func errCodeOf(body []byte) string {
	var env struct {
		Error struct {
			Code *string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil || env.Error.Code == nil {
		return ""
	}
	return *env.Error.Code
}

// ---------------------------------------------------------------------------
// Chaos loader: records starts per workload, injects an intermittent
// (~14%) cold-load failure on ONE workload via a deterministic counter rule
// (every 7th start, counting from the 3rd) and records every started handle.
// ---------------------------------------------------------------------------

// chaosLoader wraps the fake loader for the storm.
type chaosLoader struct {
	inner *fake.Loader

	// flakyID is the workload whose cold loads intermittently fail.
	flakyID string

	mu               sync.Mutex
	startsByWorkload map[string]int
	handles          []adapters.ProcessHandle
	failures         int
}

func newChaosLoader(t *testing.T, flakyID string) *chaosLoader {
	t.Helper()
	inner, err := fake.NewLoader(fake.LoaderConfig{
		StartDelay: 10 * time.Millisecond,
		Server: fake.ServerConfig{
			ChatReply:    "chaos storm deterministic fake reply alpha beta gamma delta",
			StreamChunks: 4,
			ChunkDelay:   25 * time.Millisecond, // ~100ms SSE streams
		},
	})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })
	return &chaosLoader{inner: inner, flakyID: flakyID, startsByWorkload: map[string]int{}}
}

// Start implements adapters.WorkloadLoader: it counts every start per
// workload and fails every 7th start of the flaky workload (rule
// starts%7 == 3 → starts 3, 10, 17, ...): an intermittent cold-load failure
// that is deterministic, never luck. The pre-storm warmup consumes starts 1
// and 2, so the FIRST ik-medium request inside the storm fails.
func (l *chaosLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	l.mu.Lock()
	l.startsByWorkload[w.ID]++
	starts := l.startsByWorkload[w.ID]
	fail := w.ID == l.flakyID && starts%7 == 3
	if fail {
		l.failures++
	}
	l.mu.Unlock()
	if fail {
		return nil, errors.New("chaos: injected cold-load failure for " + w.ID)
	}
	h, err := l.inner.Start(ctx, w)
	if err == nil && h != nil {
		l.mu.Lock()
		l.handles = append(l.handles, h)
		l.mu.Unlock()
	}
	return h, err
}

func (l *chaosLoader) startsFor(workloadID string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.startsByWorkload[workloadID]
}

func (l *chaosLoader) failureCount() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.failures
}

// readyHandles returns every started handle currently in StateReady.
func (l *chaosLoader) readyHandles() []*fake.FakeHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []*fake.FakeHandle
	for _, h := range l.handles {
		if fh, ok := h.(*fake.FakeHandle); ok && fh.State() == adapters.StateReady {
			out = append(out, fh)
		}
	}
	return out
}

func (l *chaosLoader) allHandles() []*fake.FakeHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]*fake.FakeHandle, 0, len(l.handles))
	for _, h := range l.handles {
		fh, ok := h.(*fake.FakeHandle)
		if !ok {
			continue
		}
		out = append(out, fh)
	}
	return out
}

// ---------------------------------------------------------------------------
// Storm bookkeeping.
// ---------------------------------------------------------------------------

// streamRecord is one SSE stream driven through the router during the storm.
// Every stream MUST end in exactly one explained outcome: completed ([DONE]),
// intentionally cancelled by the client, or terminated by an injected engine
// crash (the scheduler never stops a resident with in-flight references, so
// any other truncation is a test failure).
type streamRecord struct {
	model     string
	startedAt time.Time
	endedAt   time.Time
	done      bool
	cancelled bool
}

// stormMetrics counts every chaos driver outcome.
type stormMetrics struct {
	nonStreamOK         atomic.Int64
	streamDone          atomic.Int64
	streamCancelled     atomic.Int64
	streamAborted       atomic.Int64 // ended without [DONE], not cancelled: needs a crash
	nonStreamCrashAbort atomic.Int64 // 200 with truncated body: needs a crash
	admission503        atomic.Int64 // engine_start_failed / insufficient_capacity
	crashRace502        atomic.Int64 // engine died before the first response byte
	loadTimeout504      atomic.Int64
	queueFull429        atomic.Int64
	queuedWaiterDrops   atomic.Int64 // mid-load waiter disconnects (context deadline)
	impossibleFastFails atomic.Int64 // scheduler-level impossible placement fails fast
	acquireLoadFails    atomic.Int64 // injected cold-load failures surfaced to waiters
	injectedFailures    atomic.Int64
	injectedCrashes     atomic.Int64
	invariantSamples    atomic.Int64
	invariantViolations atomic.Int64
}

// TestMixedEngineChaosContention is the high-concurrency mixed-engine chaos
// storm: a constrained 2×24 GiB CUDA GPU + 64 GiB host-RAM ledger, MaxLoaded
// 3, MinResidency 40ms and IdleTTL 150ms drive five heterogeneous catalog
// entries across ALL THREE registered adapters (llama-server, ik-llama-server,
// mistralrs) — including a 32 GiB multi-GPU tensor split and a demonstrably
// impossible 64 GiB workload. 3 rounds × 16 concurrent goroutines fire
// non-streaming requests, SSE streams, mid-load waiter disconnects, mid-stream
// client disconnects and intermittent cold-load failures while a crash
// injector periodically kills a ready engine and a background checker
// continuously samples ledger.InvariantCheck().
//
// Hard assertions:
//   - ledger.InvariantCheck() == nil on EVERY sample (zero double-booking,
//     never exceeding UsableBytes on cuda:0, cuda:1 or host-ram);
//   - impossible-giant ALWAYS answers 503 insufficient_capacity fast, with
//     ZERO loader invocations (impossible placement never evicts, never waits);
//   - ZERO non-disconnected, non-crashed SSE streams are evicted mid-stream;
//   - after Router.Close: InvariantCheck() == nil, ReservedBytes == 0 on
//     EVERY device and zero surviving active handles.
func TestMixedEngineChaosContention(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t,
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
		testHostRAM(64*testGib),
	)

	const (
		rounds       = 3
		workersRound = 16
		stormTimeout = 25 * time.Second
	)

	entrySmall := ledgerEntry(t, chaosWorkload(t, "chaos-llama-small", "llama-server", "cuda", 10*testGib), fixedEstimate(10*testGib))
	entryIK := ledgerEntry(t, chaosWorkload(t, "chaos-ik-medium", "ik-llama-server", "cuda", 12*testGib), fixedEstimate(12*testGib))
	entrySplit := ledgerEntry(t, chaosWorkload(t, "chaos-llama-large-split", "llama-server", "cuda", 32*testGib), fixedEstimate(32*testGib))
	entryCPU := ledgerEntry(t, chaosWorkload(t, "chaos-mistral-safetensors-cpu", "mistralrs", "cpu", 8*testGib), fixedEstimate(8*testGib))
	entryImpossible := ledgerEntry(t, chaosWorkload(t, "chaos-impossible-giant", "llama-server", "cuda", 64*testGib), fixedEstimate(64*testGib))
	entryCPU.Workload.ModelSet.Format = "safetensors" // realistic: the mistralrs entry serves a safetensors set

	loader := newChaosLoader(t, entryIK.Workload.ID)
	rt, srv := testRouter(t, Config{
		MaxLoaded:    3,
		Ledger:       ledger,
		MinResidency: 40 * time.Millisecond,
		IdleTTL:      150 * time.Millisecond, // aggressive idle churn: constant eviction/reload pressure
		LoadTimeout:  20 * time.Second,
	}, loader, entrySmall, entryIK, entrySplit, entryCPU, entryImpossible)

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	// --- Pre-storm deterministic churn -------------------------------------
	// Drive exactly TWO cold ik-medium loads (each followed by an idle-TTL
	// unload) so the intermittent failure rule (every 7th start, from the 3rd)
	// is guaranteed to fire on the FIRST ik-medium request inside the storm:
	// pre-storm consumes starts 1 and 2; start 3 (the first storm request)
	// fails. This makes the "intermittent cold-load failures" driver
	// deterministic, not luck.
	for i := 0; i < 2; i++ {
		lease, err := rt.sched.Acquire(ctx, entryIK)
		if err != nil {
			t.Fatalf("pre-storm ik-medium Acquire %d: %v", i, err)
		}
		lease.Release()
		// Wait for the idle-TTL unload so the next Acquire is cold again.
		deadline := time.Now().Add(5 * time.Second)
		for st := rt.sched.statusFor(entryIK); st == StatusLoading || st == StatusReady; st = rt.sched.statusFor(entryIK) {
			if time.Now().After(deadline) {
				t.Fatalf("pre-storm: ik-medium slot never unloaded (status %q)", st)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	if got := loader.startsFor(entryIK.Workload.ID); got != 2 {
		t.Fatalf("pre-storm ik-medium starts = %d, want 2", got)
	}

	// --- Background drivers -------------------------------------------------
	var metrics stormMetrics
	var firstViolation string
	var violationOnce sync.Once
	var crashMu sync.Mutex
	var crashTimes []time.Time
	recordCrash := func(at time.Time) {
		crashMu.Lock()
		crashTimes = append(crashTimes, at)
		crashMu.Unlock()
	}
	crashNear := func(start, end time.Time) bool {
		crashMu.Lock()
		defer crashMu.Unlock()
		for _, ct := range crashTimes {
			if ct.After(start.Add(-500*time.Millisecond)) && ct.Before(end.Add(500*time.Millisecond)) {
				return true
			}
		}
		return false
	}

	stormDone := make(chan struct{})
	var driversWG sync.WaitGroup

	// Periodic mid-flight engine crash injection: every 40ms kill one ready
	// engine (round-robin over the ready handles).
	driversWG.Add(1)
	go func() {
		defer driversWG.Done()
		ticker := time.NewTicker(40 * time.Millisecond)
		defer ticker.Stop()
		n := 0
		for {
			select {
			case <-stormDone:
				return
			case <-ticker.C:
				ready := loader.readyHandles()
				if len(ready) == 0 {
					continue
				}
				h := ready[n%len(ready)]
				n++
				recordCrash(time.Now())
				metrics.injectedCrashes.Add(1)
				h.InjectCrash()
			}
		}
	}()

	// Background invariant checker: continuously sample the ledger invariant
	// for the WHOLE storm (every millisecond).
	driversWG.Add(1)
	go func() {
		defer driversWG.Done()
		ticker := time.NewTicker(time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stormDone:
				return
			case <-ticker.C:
				metrics.invariantSamples.Add(1)
				if err := ledger.InvariantCheck(); err != nil {
					metrics.invariantViolations.Add(1)
					violationOnce.Do(func() { firstViolation = err.Error() })
				}
			}
		}
	}()

	// --- Stream bookkeeping -------------------------------------------------
	var streamsMu sync.Mutex
	var streams []streamRecord
	recordStream := func(rec streamRecord) {
		streamsMu.Lock()
		streams = append(streams, rec)
		streamsMu.Unlock()
	}

	possible := []CatalogEntry{entrySmall, entryIK, entrySplit, entryCPU}

	// classifyAcquire maps an acquisition failure to its metric bucket. It
	// is goroutine-safe (only atomics and t.Errorf).
	classifyAcquire := func(entry CatalogEntry, what string, status int, body []byte) {
		switch status {
		case http.StatusServiceUnavailable:
			code := errCodeOf(body)
			if code != "engine_start_failed" && code != "insufficient_capacity" {
				t.Errorf("%s on %s: 503 with unexpected code %q: %s", what, entry.PublicID, code, tailOf(string(body), 300))
				return
			}
			metrics.admission503.Add(1)
		case http.StatusBadGateway:
			// The engine crashed between admission and the first response
			// byte: a legitimate chaos outcome (never an eviction: the lease
			// holds an in-flight reference for the whole request).
			metrics.crashRace502.Add(1)
		case http.StatusGatewayTimeout:
			metrics.loadTimeout504.Add(1)
		case http.StatusTooManyRequests:
			metrics.queueFull429.Add(1)
		default:
			t.Errorf("%s on %s: unexpected status %d: %s", what, entry.PublicID, status, tailOf(string(body), 300))
		}
	}

	// postNonStream drives one non-streaming chat completion and classifies
	// the outcome.
	postNonStream := func(entry CatalogEntry, round int) {
		started := time.Now()
		wreq, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(chatBody(entry.PublicID, false)))
		if err != nil {
			t.Errorf("round %d: request build: %v", round, err)
			return
		}
		wreq.Header.Set("Content-Type", "application/json")
		resp, err := srv.Client().Do(wreq)
		if err != nil {
			if ctx.Err() != nil {
				return // storm context ended the test window
			}
			t.Errorf("round %d: %s POST: %v", round, entry.PublicID, err)
			return
		}
		defer func() { _ = resp.Body.Close() }()
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		ended := time.Now()
		if resp.StatusCode == http.StatusOK {
			var chat struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(body, &chat); err != nil || len(chat.Choices) == 0 {
				// A 200 with a truncated/invalid body means the engine died
				// mid-response: only legitimate when a crash was injected.
				if crashNear(started, ended) {
					metrics.nonStreamCrashAbort.Add(1)
					return
				}
				t.Errorf("round %d: %s 200 without choices and without any injected crash: %s",
					round, entry.PublicID, tailOf(string(body), 300))
				return
			}
			metrics.nonStreamOK.Add(1)
			return
		}
		classifyAcquire(entry, "non-stream", resp.StatusCode, body)
	}

	// postStream drives one SSE stream; cancelAfterFirstChunk simulates a
	// mid-stream client disconnect.
	postStream := func(entry CatalogEntry, round int, cancelAfterFirstChunk bool) {
		sctx, scancel := context.WithTimeout(ctx, stormTimeout)
		defer scancel()
		req, err := http.NewRequestWithContext(sctx, http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(chatBody(entry.PublicID, true)))
		if err != nil {
			t.Errorf("round %d: stream request build: %v", round, err)
			return
		}
		req.Header.Set("Content-Type", "application/json")
		started := time.Now()
		resp, err := srv.Client().Do(req)
		if err != nil {
			if sctx.Err() != nil && ctx.Err() == nil {
				t.Errorf("round %d: %s stream request failed: %v", round, entry.PublicID, err)
			}
			return // storm context ended the test window
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			classifyAcquire(entry, "stream", resp.StatusCode, body)
			return
		}
		// 200: read the SSE stream to its end (or the client cancel).
		scanner := bufio.NewScanner(resp.Body)
		sawDone, cancelled, first := false, false, true
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "data: [DONE]" {
				sawDone = true
				break
			}
			if cancelAfterFirstChunk && first && strings.HasPrefix(line, "data: ") {
				cancelled = true
				scancel() // intentional mid-stream client disconnect
				break
			}
			first = false
		}
		ended := time.Now()
		switch {
		case sawDone:
			metrics.streamDone.Add(1)
		case cancelled:
			metrics.streamCancelled.Add(1)
		default:
			metrics.streamAborted.Add(1)
		}
		recordStream(streamRecord{
			model:     entry.PublicID,
			startedAt: started,
			endedAt:   ended,
			done:      sawDone,
			cancelled: cancelled,
		})
	}

	// dropWaiter drives one scheduler-level acquisition that disconnects
	// mid-load (context cancellation while the cold load is in flight).
	dropWaiter := func(entry CatalogEntry, d time.Duration) {
		wctx, wcancel := context.WithTimeout(context.Background(), d)
		defer wcancel()
		lease, err := rt.sched.Acquire(wctx, entry)
		switch {
		case err == nil:
			lease.Release() // admitted before the disconnect fired
		case errors.Is(err, ErrPlacementImpossible):
			metrics.impossibleFastFails.Add(1)
		case errors.Is(err, context.DeadlineExceeded):
			metrics.queuedWaiterDrops.Add(1)
		case errors.Is(err, ErrQueueFull), errors.Is(err, ErrRouterClosed):
			// Bounded-queue backpressure / shutdown: valid chaos outcomes.
		default:
			// Injected cold-load failure or crash fallout surfaced to the waiter.
			metrics.acquireLoadFails.Add(1)
		}
	}

	// --- The storm: 3 rounds × 16 concurrent goroutines ----------------------
	for round := 0; round < rounds; round++ {
		var wg sync.WaitGroup
		wg.Add(workersRound)
		for i := 0; i < workersRound; i++ {
			entry := possible[i%len(possible)]
			switch {
			case i < 4:
				go func() { defer wg.Done(); postNonStream(entry, round) }()
			case i < 7:
				go func() { defer wg.Done(); postStream(entry, round, false) }()
			case i < 9:
				cancelEntry := possible[(i+2)%len(possible)]
				go func() { defer wg.Done(); postStream(cancelEntry, round, true) }()
			case i < 12:
				d := time.Duration(5+i) * time.Millisecond
				go func() { defer wg.Done(); dropWaiter(entry, d) }()
			case i == 12:
				go func() { defer wg.Done(); postNonStream(entryIK, round) }() // feeds the flaky workload
			case i == 13:
				go func() { defer wg.Done(); postStream(entrySplit, round, false) }() // multi-GPU split under pressure
			case i == 14:
				other := possible[(i+1)%len(possible)]
				go func() { defer wg.Done(); postNonStream(other, round) }()
			default:
				// impossible-giant from a disconnecting waiter: the fast
				// placement failure must surface even to a dropping waiter.
				go func() { defer wg.Done(); dropWaiter(entryImpossible, 50*time.Millisecond) }()
			}
		}
		wg.Wait()

		// The impossible-giant HTTP driver: ALWAYS a fast 503
		// insufficient_capacity, never an eviction, never a loader
		// invocation (checked globally after the storm).
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody(entryImpossible.PublicID, false))
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("round %d: impossible-giant = %d, want 503: %s", round, resp.StatusCode, tailOf(string(body), 300))
			continue
		}
		if code := errCodeOf(body); code != "insufficient_capacity" {
			t.Errorf("round %d: impossible-giant 503 code = %q, want insufficient_capacity", round, code)
		}
		metrics.admission503.Add(1)
	}

	// impossible-giant NEVER reaches the loader: demonstrable impossibility
	// fails the group before any eviction or spawn (ARCHITECTURE.md §8).
	if got := loader.startsFor(entryImpossible.Workload.ID); got != 0 {
		t.Errorf("impossible-giant loader starts = %d, want 0", got)
	}
	metrics.injectedFailures.Store(int64(loader.failureCount()))

	// --- Storm teardown ------------------------------------------------------
	close(stormDone)
	driversWG.Wait()

	if v := metrics.invariantViolations.Load(); v != 0 {
		t.Errorf("ledger invariant violated on %d sample(s); first: %s", v, firstViolation)
	}
	if metrics.invariantSamples.Load() < 100 {
		t.Errorf("invariant samples = %d, want >= 100 (the checker never ran)", metrics.invariantSamples.Load())
	}

	// ZERO non-disconnected, non-crashed SSE streams: every stream that did
	// not finish with [DONE] and was not intentionally cancelled MUST be
	// explained by an injected engine crash within its lifetime window.
	streamsMu.Lock()
	streamCopy := append([]streamRecord(nil), streams...)
	streamsMu.Unlock()
	for _, rec := range streamCopy {
		if rec.done || rec.cancelled {
			continue
		}
		if !crashNear(rec.startedAt, rec.endedAt) {
			t.Errorf("stream on %s ended without [DONE], without client cancel and without any injected crash in [%s, %s]",
				rec.model, rec.startedAt.Format(time.RFC3339Nano), rec.endedAt.Format(time.RFC3339Nano))
		}
	}

	// --- Close: every reservation released, every handle reaped --------------
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer closeCancel()
	if err := rt.Close(closeCtx); err != nil {
		t.Fatalf("Router.Close after storm: %v", err)
	}
	assertLedgerClean(t, ledger)
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("post-Close invariant: %v", err)
	}
	for _, h := range loader.allHandles() {
		if st := h.State(); st != adapters.StateStopped && st != adapters.StateCrashed {
			t.Errorf("handle %s state = %q after Close, want stopped or crashed", h.ID(), st)
		}
	}

	// Sanity: the storm actually exercised its drivers.
	if metrics.nonStreamOK.Load() == 0 {
		t.Error("storm completed zero non-streaming requests")
	}
	if metrics.streamDone.Load() == 0 {
		t.Error("storm completed zero SSE streams")
	}
	if metrics.injectedCrashes.Load() == 0 {
		t.Error("storm injected zero engine crashes")
	}
	if metrics.injectedFailures.Load() == 0 {
		t.Error("storm injected zero cold-load failures (the deterministic rule never fired)")
	}

	t.Logf("chaos storm metrics: nonStreamOK=%d streamDone=%d streamCancelled=%d streamAborted=%d nonStreamCrashAbort=%d admission503=%d crashRace502=%d loadTimeout504=%d queueFull429=%d waiterDrops=%d impossibleFastFails=%d acquireLoadFails=%d injectedFailures=%d injectedCrashes=%d invariantSamples=%d invariantViolations=%d",
		metrics.nonStreamOK.Load(), metrics.streamDone.Load(), metrics.streamCancelled.Load(), metrics.streamAborted.Load(),
		metrics.nonStreamCrashAbort.Load(), metrics.admission503.Load(), metrics.crashRace502.Load(), metrics.loadTimeout504.Load(),
		metrics.queueFull429.Load(), metrics.queuedWaiterDrops.Load(), metrics.impossibleFastFails.Load(), metrics.acquireLoadFails.Load(),
		metrics.injectedFailures.Load(), metrics.injectedCrashes.Load(), metrics.invariantSamples.Load(), metrics.invariantViolations.Load())
}

// ---------------------------------------------------------------------------
// Test 2 — Multi-GPU eviction & recovery.
// ---------------------------------------------------------------------------

// singleGPUEstimate builds the advisory estimate of a single-GPU model with
// a realistic KV cache: weights + KV cache + compute buffers + CUDA driver
// context. The estimate (not just the weights) is what the ledger books, so
// two of them (2 × ~17.1 GiB) cannot pack onto one 24 GiB GPU — single-first
// placement deterministically puts one model on each GPU while keeping both
// GPUs capacity-equal for the 0.50,0.50 tensor split.
//
// The estimate is also sized so the 32 GiB split CANNOT coexist with a
// resident even after one of them drains: 24 GiB + (24 - 17.125) GiB =
// 30.875 GiB free < 32.4 GiB the split needs (weights + one extra-GPU driver
// context). The split therefore has to wait for BOTH streams to drain and
// evict both residents — the exact Phase-3 recovery flow under test.
func singleGPUEstimate(weights, kv uint64) *hwdetect.MemoryEstimate {
	return &hwdetect.MemoryEstimate{
		WeightsBytes:       weights,
		KVCacheBytes:       kv,
		ComputeBufferBytes: 256 << 20,
		DriverContextBytes: 400 << 20,
		TotalBytes:         weights + kv + (256 << 20) + (400 << 20),
		Certainty:          hwdetect.CertaintyEstimated,
	}
}

// TestMultiGPUSplitEvictionAndRecovery proves the full multi-GPU lifecycle:
// two single-GPU models occupy cuda:0 and cuda:1 simultaneously; a 32 GiB
// tensor-split model arrives while both are STREAMING (it must wait for the
// live streams to drain — never kill them), then evicts both single-GPU
// residents cleanly, reserves BOTH GPUs with
// "--split-mode layer --tensor-split 0.50,0.50" and serves a request; the
// engine then crashes and the ledger immediately releases BOTH GPUs
// (ReservedBytes == 0), and the single-GPU models recover cleanly.
func TestMultiGPUSplitEvictionAndRecovery(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t,
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
		testHostRAM(64*testGib),
	)
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		StartDelay: 10 * time.Millisecond,
		Server: fake.ServerConfig{
			ChatReply:    "multi-gpu split deterministic fake reply",
			StreamChunks: 5,
			ChunkDelay:   100 * time.Millisecond, // ~500ms streams: comfortably observable
		},
	})

	// 10 GiB weights + 6.5 GiB KV cache + 656 MiB overhead = 17.125 GiB
	// booked per single-GPU model (see singleGPUEstimate for the sizing).
	xEst := singleGPUEstimate(10*testGib, (13*testGib)/2)
	yEst := singleGPUEstimate(10*testGib, (13*testGib)/2)
	sEst := fixedEstimate(32 * testGib)
	entryX := ledgerEntry(t, ledgerWorkload(t, "split-x", "cuda", 10*testGib), xEst)
	entryY := ledgerEntry(t, ledgerWorkload(t, "split-y", "cuda", 10*testGib), yEst)
	entryS := ledgerEntry(t, ledgerWorkload(t, "split-large", "cuda", 32*testGib), sEst)

	rt, srv := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 50 * time.Millisecond,
		IdleTTL:      30 * time.Second, // no idle interference: eviction is demand-driven only
		LoadTimeout:  20 * time.Second,
	}, loader, entryX, entryY, entryS)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	// 1. Two single-GPU models coexist: one on cuda:0, one on cuda:1
	//    (2 × ~17.1 GiB cannot pack onto one 24 GiB GPU; single-first
	//    places the second model on the only GPU with room).
	leaseX, err := rt.sched.Acquire(ctx, entryX)
	if err != nil {
		t.Fatalf("Acquire X: %v", err)
	}
	leaseX.Release() // the streams below provide the in-flight references
	leaseY, err := rt.sched.Acquire(ctx, entryY)
	if err != nil {
		t.Fatalf("Acquire Y: %v", err)
	}
	leaseY.Release()
	hX, hY := loader.handle(0), loader.handle(1)
	if hX == nil || hY == nil {
		t.Fatal("handles for X, Y missing")
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != xEst.TotalBytes {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d (X's placement)", got, xEst.TotalBytes)
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 1)); got != yEst.TotalBytes {
		t.Errorf("cuda:1 ReservedBytes = %d, want %d (Y's placement)", got, yEst.TotalBytes)
	}
	if got := reservedBytesOf(t, ledger, HostRAMDeviceID); got != 2*(256<<20) {
		t.Errorf("host-ram ReservedBytes = %d, want %d (2× GPU host overhead)", got, 2*(256<<20))
	}
	// Single-GPU placements: explicit main GPU, no split.
	if !hasFlagPair(hX.Workload().Options.ExtraArgs, "--main-gpu", "0") ||
		!hasFlagPair(hX.Workload().Options.ExtraArgs, "--split-mode", "none") {
		t.Errorf("X options = %v, want --main-gpu 0 --split-mode none", hX.Workload().Options.ExtraArgs)
	}
	if !hasFlagPair(hY.Workload().Options.ExtraArgs, "--main-gpu", "1") ||
		!hasFlagPair(hY.Workload().Options.ExtraArgs, "--split-mode", "none") {
		t.Errorf("Y options = %v, want --main-gpu 1 --split-mode none", hY.Workload().Options.ExtraArgs)
	}

	// 2. MinResidency elapses, then BOTH models start streaming.
	time.Sleep(100 * time.Millisecond)
	streamX := startStream(t, srv, entryX.PublicID)
	streamY := startStream(t, srv, entryY.PublicID)
	defer streamX.close()
	defer streamY.close()

	// 3. The 32 GiB tensor-split model arrives WHILE both streams are live:
	//    it must wait for the streams to drain — never kill them.
	sLeases := make(chan *Lease, 1)
	sErr := make(chan error, 1)
	go func() {
		l, err := rt.sched.Acquire(context.Background(), entryS)
		if err != nil {
			sErr <- err
			return
		}
		sLeases <- l
	}()

	time.Sleep(150 * time.Millisecond) // streams live ~350ms more: S must NOT be admitted yet
	select {
	case <-sLeases:
		t.Fatal("S was admitted while X and Y streams were still in flight")
	case err := <-sErr:
		t.Fatalf("S Acquire failed early: %v", err)
	default:
	}
	// X and Y are marked draining but STILL READY and streaming (never killed).
	for _, pair := range []struct {
		entry CatalogEntry
		h     *fake.FakeHandle
	}{{entryX, hX}, {entryY, hY}} {
		rt.sched.mu.Lock()
		slot := rt.sched.slots[pair.entry.Workload.ResidencyKey()]
		draining := slot != nil && slot.draining && slot.state == slotReady
		rt.sched.mu.Unlock()
		if !draining {
			t.Errorf("%s was not marked draining while S waits", pair.entry.PublicID)
		}
		if pair.h.State() != adapters.StateReady {
			t.Errorf("%s handle state = %q while streaming under eviction pressure, want ready", pair.entry.PublicID, pair.h.State())
		}
	}

	// 4. Drain both streams: they complete with [DONE]; X and Y drain to
	//    zero in-flight, stop, get reaped and release their reservations.
	streamX.drain(t)
	streamY.drain(t)

	select {
	case lease := <-sLeases:
		defer lease.Release()
	case err := <-sErr:
		t.Fatalf("S Acquire failed after the streams drained: %v", err)
	case <-time.After(20 * time.Second):
		t.Fatal("S was never admitted after the streams drained")
	}

	// 5. S reserved BOTH GPUs with the deterministic 0.50,0.50 layer split.
	hS := loader.handle(2)
	if hS == nil {
		t.Fatal("no handle recorded for S")
	}
	opts := hS.Workload().Options
	if !hasFlagPair(opts.ExtraArgs, "--split-mode", "layer") ||
		!hasFlagPair(opts.ExtraArgs, "--tensor-split", "0.50,0.50") {
		t.Errorf("S options = %v, want --split-mode layer --tensor-split 0.50,0.50", opts.ExtraArgs)
	}
	half := (32*testGib + (400 << 20)) / 2
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != half {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d (S's half)", got, half)
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 1)); got != half {
		t.Errorf("cuda:1 ReservedBytes = %d, want %d (S's half)", got, half)
	}
	if got := reservedBytesOf(t, ledger, HostRAMDeviceID); got != 256<<20 {
		t.Errorf("host-ram ReservedBytes = %d, want %d (S's host overhead only)", got, 256<<20)
	}
	if hX.State() != adapters.StateStopped || hY.State() != adapters.StateStopped {
		t.Errorf("evicted handles X=%q Y=%q, want stopped", hX.State(), hY.State())
	}

	// 6. S serves a real request through the router.
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody(entryS.PublicID, false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("S completion = %d, want 200: %s", resp.StatusCode, tailOf(string(body), 300))
	}

	// 7. Crash: the ledger IMMEDIATELY releases BOTH GPUs (ReservedBytes 0
	//    on cuda:0, cuda:1 and host-ram) once the process is reaped.
	hS.InjectCrash()
	deadline := time.Now().Add(10 * time.Second)
	for {
		c0 := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0))
		c1 := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 1))
		ch := reservedBytesOf(t, ledger, HostRAMDeviceID)
		if c0 == 0 && c1 == 0 && ch == 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("after S crash: cuda:0=%d cuda:1=%d host-ram=%d, want all 0 (reservations released on reap)", c0, c1, ch)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("invariant after S crash: %v", err)
	}
	if got := rt.sched.statusFor(entryS); got != StatusFailed {
		t.Errorf("S status after crash = %q, want failed", got)
	}

	// 8. Recovery: the single-GPU models cleanly load again — one on each
	//    GPU — with their reservations booked.
	leaseX2, err := rt.sched.Acquire(ctx, entryX)
	if err != nil {
		t.Fatalf("recovery Acquire X: %v", err)
	}
	defer leaseX2.Release()
	leaseY2, err := rt.sched.Acquire(ctx, entryY)
	if err != nil {
		t.Fatalf("recovery Acquire Y: %v", err)
	}
	defer leaseY2.Release()
	hX2, hY2 := loader.handle(3), loader.handle(4)
	if hX2 == nil || hY2 == nil {
		t.Fatal("recovered handles missing")
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != xEst.TotalBytes {
		t.Errorf("recovered cuda:0 ReservedBytes = %d, want %d", got, xEst.TotalBytes)
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 1)); got != yEst.TotalBytes {
		t.Errorf("recovered cuda:1 ReservedBytes = %d, want %d", got, yEst.TotalBytes)
	}
	if !hasFlagPair(hX2.Workload().Options.ExtraArgs, "--main-gpu", "0") {
		t.Errorf("recovered X options = %v, want --main-gpu 0", hX2.Workload().Options.ExtraArgs)
	}
	if !hasFlagPair(hY2.Workload().Options.ExtraArgs, "--main-gpu", "1") {
		t.Errorf("recovered Y options = %v, want --main-gpu 1", hY2.Workload().Options.ExtraArgs)
	}

	// 9. Close: the ledger is provably clean.
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer closeCancel()
	if err := rt.Close(closeCtx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// liveStream is one SSE stream in flight against the router under test.
type liveStream struct {
	resp    *http.Response
	scanner *bufio.Scanner
}

// startStream opens one SSE chat completion and waits for its first chunk.
func startStream(t *testing.T, srv *httptest.Server, model string) *liveStream {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(chatBody(model, true)))
	if err != nil {
		t.Fatalf("stream request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		t.Fatalf("POST stream = %d, want 200: %s", resp.StatusCode, tailOf(string(body), 300))
	}
	scanner := bufio.NewScanner(resp.Body)
	if !scanner.Scan() {
		_ = resp.Body.Close()
		t.Fatal("no SSE chunk received")
	}
	return &liveStream{resp: resp, scanner: scanner}
}

// drain reads the stream to its end and asserts the [DONE] terminator.
func (s *liveStream) drain(t *testing.T) {
	t.Helper()
	sawDone := false
	for s.scanner.Scan() {
		if strings.TrimSpace(s.scanner.Text()) == "data: [DONE]" {
			sawDone = true
		}
	}
	if err := s.scanner.Err(); err != nil {
		_ = s.resp.Body.Close()
		t.Fatalf("SSE stream: %v", err)
	}
	_ = s.resp.Body.Close()
	if !sawDone {
		t.Fatal("SSE stream ended without data: [DONE]")
	}
}

// close releases the stream without draining (failure-path cleanup).
func (s *liveStream) close() { _ = s.resp.Body.Close() }
