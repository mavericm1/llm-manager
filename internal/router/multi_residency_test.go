package router

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Workstream 3E: reservation-backed multi-model residency. Every test here
// exercises the multi-slot scheduler (MaxLoaded >= 1 with independent
// slots) and — where a ledger is configured — the reservation-backed
// admission path (plan → TryReserve → hold through reap → release).

// estimateOverhead is the on-the-fly estimate overhead added to the weights
// by hwdetect.EstimateWorkloadMemory for a CUDA workload without GGUF
// dimension metadata: compute workspace (256 MiB) + CUDA driver context
// (~400 MiB); the KV cache is zero because the test workloads carry no
// layer/KV-head/head-dim metadata.
const estimateOverhead = (256 << 20) + (400 << 20)

// ledgerWorkload builds a fake-engine workload for ledger tests: the adapter
// is the real "llama-server" (placement translation is defined for the
// registered adapters; the fake loader accepts any non-empty adapter name),
// the backend and the weights footprint are as given.
func ledgerWorkload(t *testing.T, id, backend string, weightsBytes uint64) adapters.Workload {
	t.Helper()
	w := newTestWorkload(t, id, id)
	w.Engine.Adapter = "llama-server"
	w.Engine.Backend = backend
	if len(w.Members) > 0 {
		w.Members[0].Size = int64(weightsBytes)
	}
	return w
}

// ledgerEntry builds a provisioned catalog entry for the workload. A nil
// estimate exercises the on-the-fly estimate computation (3E); an explicit
// estimate pins the capacity arithmetic exactly.
func ledgerEntry(t *testing.T, w adapters.Workload, estimate *hwdetect.MemoryEstimate) CatalogEntry {
	t.Helper()
	return CatalogEntry{
		PublicID:       w.PublicModelID,
		Workload:       w,
		Capabilities:   fake.DefaultCapabilities(),
		Provisioned:    true,
		MemoryEstimate: estimate,
	}
}

// reservedBytesOf returns the ledger-reserved bytes booked on one device.
func reservedBytesOf(t *testing.T, l *ResourceLedger, id DeviceID) uint64 {
	t.Helper()
	d, ok := findDevice(l.Snapshot(), id)
	if !ok {
		t.Fatalf("ledger has no device %q", id)
	}
	return d.ReservedBytes
}

// assertLedgerClean fails when any device still holds reserved bytes or the
// ledger invariant is broken.
func assertLedgerClean(t *testing.T, l *ResourceLedger) {
	t.Helper()
	for _, d := range l.Snapshot() {
		if d.ReservedBytes != 0 {
			t.Errorf("device %s ReservedBytes = %d, want 0", d.ID, d.ReservedBytes)
		}
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant: %v", err)
	}
}

// TestMultiSlotConcurrentCoexistence verifies that MaxLoaded > 1 admits
// distinct workloads CONCURRENTLY: three engines coexist as resident slots,
// each with its own single-flight load, and a ready resident serves fresh
// requests on the atomic fast path while the others are still cold-loading.
func TestMultiSlotConcurrentCoexistence(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 300 * time.Millisecond})
	entryA := ledgerEntry(t, ledgerWorkload(t, "multi-a", "cpu", 4096), nil)
	entryB := ledgerEntry(t, ledgerWorkload(t, "multi-b", "cpu", 4096), nil)
	entryC := ledgerEntry(t, ledgerWorkload(t, "multi-c", "cpu", 4096), nil)
	rt, srv := testRouter(t, Config{
		MaxLoaded:   3,
		IdleTTL:     30 * time.Second, // no idle interference
		LoadTimeout: 20 * time.Second,
	}, loader, entryA, entryB, entryC)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// A loads first and stays resident.
	leaseA, err := rt.sched.Acquire(ctx, entryA)
	if err != nil {
		t.Fatalf("Acquire A: %v", err)
	}
	defer leaseA.Release()

	// B and C cold-load CONCURRENTLY (MaxLoaded=3: distinct workloads
	// coexist instead of serializing behind a single slot).
	bLeases := make(chan *Lease, 1)
	cLeases := make(chan *Lease, 1)
	errCh := make(chan error, 2)
	go func() {
		l, err := rt.sched.Acquire(ctx, entryB)
		if err != nil {
			errCh <- err
			return
		}
		bLeases <- l
	}()
	go func() {
		l, err := rt.sched.Acquire(ctx, entryC)
		if err != nil {
			errCh <- err
			return
		}
		cLeases <- l
	}()

	// Mid-flight: both cold loads run AT THE SAME TIME (two slotLoading
	// slots beside the ready A slot).
	time.Sleep(100 * time.Millisecond)
	rt.sched.mu.Lock()
	loading, total := 0, len(rt.sched.slots)
	for _, slot := range rt.sched.slots {
		if slot.state == slotLoading {
			loading++
		}
	}
	rt.sched.mu.Unlock()
	if loading != 2 || total != 3 {
		t.Errorf("mid-flight: %d slots (%d loading), want 3 slots with 2 concurrent loads", total, loading)
	}

	var leaseB, leaseC *Lease
	select {
	case leaseB = <-bLeases:
	case err := <-errCh:
		t.Fatalf("Acquire B: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("B was never admitted")
	}
	defer leaseB.Release()
	select {
	case leaseC = <-cLeases:
	case err := <-errCh:
		t.Fatalf("Acquire C: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("C was never admitted")
	}
	defer leaseC.Release()

	// One shared start per resident; one in-flight reference per slot.
	if got := loader.startCount(); got != 3 {
		t.Errorf("loader starts = %d, want 3 (one per resident)", got)
	}
	if got := inFlightOf(t, rt); got != 3 {
		t.Errorf("inFlight = %d, want 3 (one per resident slot)", got)
	}

	// The ready A resident serves a fresh request immediately (atomic fast
	// path) while B and C are already resident beside it.
	leaseA2, err := rt.sched.Acquire(ctx, entryA)
	if err != nil {
		t.Fatalf("fast-path Acquire A: %v", err)
	}
	leaseA2.Release()

	// GET /v1/models reports accurate per-model status across all slots.
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d, want 200: %s", resp.StatusCode, body)
	}
	var models struct {
		Data []struct {
			ID     string `json:"id"`
			Status string `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	ready := map[string]bool{}
	for _, m := range models.Data {
		if m.Status == "ready" {
			ready[m.ID] = true
		}
	}
	for _, id := range []string{"multi-a", "multi-b", "multi-c"} {
		if !ready[id] {
			t.Errorf("model %s not reported ready on /v1/models: %s", id, body)
		}
	}
}

// TestLedgerLRVPackingAndSelectiveEviction verifies reservation-backed
// packing on a 24 GiB GPU: two 10 GiB-weight models coexist (each booking
// ~10.64 GiB with the CUDA driver context + compute buffers); a 14 GiB-weight
// model then evicts the MINIMAL LRU prefix — BOTH residents, because neither
// alone frees enough — while a later small model coexists with the resident
// instead of evicting it (eviction is minimal, never reflexive).
func TestLedgerLRVPackingAndSelectiveEviction(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t, testGPU(0, 24*testGib), testHostRAM(64*testGib))
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 10 * time.Millisecond})
	entryA := ledgerEntry(t, ledgerWorkload(t, "pack-a", "cuda", 10*testGib), nil)
	entryB := ledgerEntry(t, ledgerWorkload(t, "pack-b", "cuda", 10*testGib), nil)
	entryC := ledgerEntry(t, ledgerWorkload(t, "pack-c", "cuda", 14*testGib), nil)
	entryD := ledgerEntry(t, ledgerWorkload(t, "pack-d", "cuda", 5*testGib), nil)
	rt, _ := testRouter(t, Config{
		MaxLoaded:    3,
		Ledger:       ledger,
		MinResidency: 50 * time.Millisecond,
		IdleTTL:      30 * time.Second, // no idle interference
		LoadTimeout:  20 * time.Second,
	}, loader, entryA, entryB, entryC, entryD)

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	// A and B PACK onto the single 24 GiB GPU (2 × ~10.64 GiB ≤ 24 GiB).
	leaseA, err := rt.sched.Acquire(ctx, entryA)
	if err != nil {
		t.Fatalf("Acquire A: %v", err)
	}
	leaseB, err := rt.sched.Acquire(ctx, entryB)
	if err != nil {
		t.Fatalf("Acquire B: %v", err)
	}
	leaseA.Release()
	leaseB.Release()

	wantEach := uint64(10*testGib) + estimateOverhead
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != 2*wantEach {
		t.Fatalf("cuda:0 ReservedBytes = %d, want %d (A+B packed)", got, 2*wantEach)
	}

	// MinResidency elapses: both idle residents become eviction candidates.
	time.Sleep(150 * time.Millisecond)

	// C (14 GiB weights → ~14.64 GiB booked) fits NEITHER alongside A nor
	// alongside B alone, but fits once BOTH are released: the minimal LRU
	// eviction prefix is exactly [A, B].
	cLeases := make(chan *Lease, 1)
	cErr := make(chan error, 1)
	go func() {
		l, err := rt.sched.Acquire(ctx, entryC)
		if err != nil {
			cErr <- err
			return
		}
		cLeases <- l
	}()
	var leaseC *Lease
	select {
	case leaseC = <-cLeases:
	case err := <-cErr:
		t.Fatalf("Acquire C: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("C was never admitted after evicting A and B")
	}
	defer leaseC.Release()

	hA, hB, hC := loader.handle(0), loader.handle(1), loader.handle(2)
	if hA == nil || hB == nil || hC == nil {
		t.Fatal("handles for A, B, C missing")
	}
	if hA.State() != adapters.StateStopped || hB.State() != adapters.StateStopped {
		t.Errorf("evicted handles A=%q B=%q, want stopped", hA.State(), hB.State())
	}
	if hC.State() != adapters.StateReady {
		t.Errorf("handle C state = %q, want ready", hC.State())
	}
	wantC := uint64(14*testGib) + estimateOverhead
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != wantC {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d (only C's placement)", got, wantC)
	}
	if got := rt.sched.statusFor(entryA); got != StatusUnloaded {
		t.Errorf("A status = %q after eviction, want unloaded", got)
	}
	if got := rt.sched.statusFor(entryB); got != StatusUnloaded {
		t.Errorf("B status = %q after eviction, want unloaded", got)
	}

	// D (5 GiB weights → ~5.6 GiB booked) fits the REMAINING free capacity:
	// it coexists with C instead of evicting it.
	leaseD, err := rt.sched.Acquire(ctx, entryD)
	if err != nil {
		t.Fatalf("Acquire D: %v", err)
	}
	defer leaseD.Release()
	if hC.State() != adapters.StateReady {
		t.Errorf("handle C state = %q after D coalesced in, want ready (selective eviction)", hC.State())
	}
	if got := loader.startCount(); got != 4 {
		t.Errorf("loader starts = %d, want 4 (A, B, C, D — no extra reload)", got)
	}
}

// TestLedgerImpossiblePlacementFailsFast503 verifies demonstrable
// impossibility (a 40 GiB-weight model on a single 24 GiB GPU): an
// actionable 503 in well under 500ms — never a LoadTimeout wait, never an
// eviction of healthy residents, zero loader invocations, zero ledger
// reservations.
func TestLedgerImpossiblePlacementFailsFast503(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t, testGPU(0, 24*testGib), testHostRAM(64*testGib))
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := ledgerEntry(t, ledgerWorkload(t, "impossible", "cuda", 40*testGib), nil)
	rt, srv := testRouter(t, Config{
		MaxLoaded:   2,
		Ledger:      ledger,
		LoadTimeout: 30 * time.Second, // a fast 503 must NOT wait this out
	}, loader, entry)

	start := time.Now()
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("impossible", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	elapsed := time.Since(start)

	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("impossible placement = %d, want 503: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "insufficient_capacity" {
		t.Errorf("error code = %v, want insufficient_capacity", env.Error.Code)
	}
	if elapsed >= 500*time.Millisecond {
		t.Errorf("impossible placement answered in %v, want < 500ms (fail fast, never LoadTimeout)", elapsed)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 (impossible placement never spawns)", got)
	}
	assertLedgerClean(t, ledger)
	if got := rt.sched.statusFor(entry); got != StatusFailed {
		t.Errorf("status = %q, want failed", got)
	}
}

// flakyLoader fails its FIRST Start, then delegates to the inner loader.
type flakyLoader struct {
	inner adapters.WorkloadLoader
	boom  error

	mu    sync.Mutex
	calls int
}

// Start implements adapters.WorkloadLoader.
func (f *flakyLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	f.mu.Lock()
	f.calls++
	first := f.calls == 1
	f.mu.Unlock()
	if first {
		return nil, f.boom
	}
	return f.inner.Start(ctx, w)
}

// TestLedgerFailedLoadReleasesReservation verifies the reservation lifecycle
// on a failed cold load: the placement's reservation is released
// IMMEDIATELY (ReservedBytes back to zero, status failed), a retry after the
// failure reserves cleanly again, and Close leaves the ledger provably
// clean.
func TestLedgerFailedLoadReleasesReservation(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t, testGPU(0, 24*testGib), testHostRAM(64*testGib))
	inner, err := fake.NewLoader(fake.LoaderConfig{StartDelay: 10 * time.Millisecond})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })
	loader := &flakyLoader{inner: inner, boom: errors.New("injected spawn failure")}
	entry := ledgerEntry(t, ledgerWorkload(t, "flaky", "cuda", 10*testGib), nil)
	rt, _ := testRouter(t, Config{
		MaxLoaded:   2,
		Ledger:      ledger,
		LoadTimeout: 10 * time.Second,
	}, loader, entry)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// First attempt: the engine start fails; the reservation booked for the
	// placement is released immediately.
	if _, err := rt.sched.Acquire(ctx, entry); err == nil {
		t.Fatal("Acquire with failing loader = nil error, want failure")
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != 0 {
		t.Errorf("cuda:0 ReservedBytes = %d after failed load, want 0 (reservation released)", got)
	}
	if got := reservedBytesOf(t, ledger, HostRAMDeviceID); got != 0 {
		t.Errorf("host-ram ReservedBytes = %d after failed load, want 0", got)
	}
	if got := rt.sched.statusFor(entry); got != StatusFailed {
		t.Errorf("status after failed load = %q, want failed", got)
	}

	// Second attempt: the loader succeeds; the placement reserves cleanly
	// (GPU share + the 256 MiB host-RAM overhead).
	lease, err := rt.sched.Acquire(ctx, entry)
	if err != nil {
		t.Fatalf("Acquire after failed load: %v", err)
	}
	wantEach := uint64(10*testGib) + estimateOverhead
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != wantEach {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d", got, wantEach)
	}
	if got := reservedBytesOf(t, ledger, HostRAMDeviceID); got != 256<<20 {
		t.Errorf("host-ram ReservedBytes = %d, want %d (GPU host overhead)", got, 256<<20)
	}
	lease.Release()

	// Close releases everything: the ledger is provably clean.
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer closeCancel()
	if err := rt.sched.Close(closeCtx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// TestActiveStreamSurvivesEvictionPressure verifies that an ACTIVE SSE
// stream is never evicted: while A streams, an 18 GiB-weight model C needs
// the GPU — it fits the TOTAL capacity (a capacity plan exists) but not the
// free capacity, so C WAITS (A is marked draining, never killed). When the
// stream completes, A drains to zero in-flight, stops, its reservation is
// released and C's placement books cleanly.
func TestActiveStreamSurvivesEvictionPressure(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t, testGPU(0, 24*testGib), testHostRAM(64*testGib))
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		StartDelay: 10 * time.Millisecond,
		Server: fake.ServerConfig{
			ChatReply:    "alpha beta gamma delta epsilon zeta",
			StreamChunks: 6,
			ChunkDelay:   120 * time.Millisecond, // ~720ms stream
		},
	})
	entryA := ledgerEntry(t, ledgerWorkload(t, "stream-a", "cuda", 10*testGib), nil)
	entryC := ledgerEntry(t, ledgerWorkload(t, "stream-c", "cuda", 18*testGib), nil)
	rt, srv := testRouter(t, Config{
		MaxLoaded:    2,
		Ledger:       ledger,
		MinResidency: 50 * time.Millisecond,
		IdleTTL:      30 * time.Second, // no idle interference
		LoadTimeout:  20 * time.Second,
	}, loader, entryA, entryC)

	// A cold-loads and starts streaming SSE.
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(chatBody("stream-a", true)))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("POST stream = %d, want 200: %s", resp.StatusCode, body)
	}
	scanner := bufio.NewScanner(resp.Body)
	if !scanner.Scan() {
		t.Fatal("no SSE chunk received")
	}

	// Mid-stream: C (18 GiB weights → ~18.6 GiB booked) needs the GPU. It
	// must WAIT while A's stream lives — an active stream is never evicted.
	cLeases := make(chan *Lease, 1)
	cErr := make(chan error, 1)
	go func() {
		l, err := rt.sched.Acquire(context.Background(), entryC)
		if err != nil {
			cErr <- err
			return
		}
		cLeases <- l
	}()

	time.Sleep(200 * time.Millisecond)
	select {
	case <-cLeases:
		t.Fatal("C was admitted while A's stream was still in flight")
	case err := <-cErr:
		t.Fatalf("C Acquire failed: %v", err)
	default:
	}
	// A is marked draining but STILL READY and streaming (never killed).
	rt.sched.mu.Lock()
	slotA := rt.sched.slots[entryA.Workload.ResidencyKey()]
	draining := slotA != nil && slotA.draining && slotA.state == slotReady
	rt.sched.mu.Unlock()
	if !draining {
		t.Error("A was not marked draining while C waits")
	}
	hA := loader.handle(0)
	if hA == nil || hA.State() != adapters.StateReady {
		t.Errorf("handle A state = %v while streaming under eviction pressure, want ready", hA.State())
	}

	// Finish the stream: the proxy releases the lease, A drains to zero
	// in-flight, stops, and C's reservation books cleanly.
	for scanner.Scan() {
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("SSE stream: %v", err)
	}

	select {
	case lease := <-cLeases:
		lease.Release()
	case err := <-cErr:
		t.Fatalf("C Acquire failed after the stream ended: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("C was never admitted after A's stream ended")
	}
	if hA.State() != adapters.StateStopped {
		t.Errorf("handle A state = %q after its stream ended, want stopped", hA.State())
	}
	wantC := uint64(18*testGib) + estimateOverhead
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != wantC {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d (only C's placement)", got, wantC)
	}
}

// TestLedgerTensorSplitMultiGPU verifies the multi-GPU placement path: a
// 32 GiB estimate on two 24 GiB GPUs splits proportionally across both
// (single-first exhausts into tensor-split), translates into the llama-server
// flags "--split-mode layer --tensor-split 0.50,0.50", books both GPUs in
// the ledger, and releases BOTH reservations on Close.
func TestLedgerTensorSplitMultiGPU(t *testing.T) {
	t.Parallel()
	ledger := mustNewLedger(t,
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
		testHostRAM(64*testGib),
	)
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 10 * time.Millisecond})
	estimate := &hwdetect.MemoryEstimate{
		WeightsBytes: 32 * testGib,
		TotalBytes:   32 * testGib,
		Certainty:    hwdetect.CertaintyEstimated,
	}
	entry := ledgerEntry(t, ledgerWorkload(t, "split", "cuda", 32*testGib), estimate)
	rt, _ := testRouter(t, Config{
		MaxLoaded:   2,
		Ledger:      ledger,
		LoadTimeout: 20 * time.Second,
	}, loader, entry)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	lease, err := rt.sched.Acquire(ctx, entry)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}

	h := loader.handle(0)
	if h == nil {
		t.Fatal("no handle recorded")
	}
	// The placement translated into llama-server multi-GPU flags: equal
	// 24 GiB shares → ratios "0.50,0.50" in ascending GPUIndex order.
	opts := h.Workload().Options
	if !hasFlagPair(opts.ExtraArgs, "--split-mode", "layer") ||
		!hasFlagPair(opts.ExtraArgs, "--tensor-split", "0.50,0.50") {
		t.Errorf("translated options = %v, want --split-mode layer --tensor-split 0.50,0.50", opts.ExtraArgs)
	}

	// Both GPUs booked the proportional halves (32 GiB + 400 MiB extra-GPU
	// driver context, split evenly) plus the host-RAM overhead.
	half := (32*testGib + (400 << 20)) / 2
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 0)); got != half {
		t.Errorf("cuda:0 ReservedBytes = %d, want %d", got, half)
	}
	if got := reservedBytesOf(t, ledger, GPUDeviceID(DeviceKindCUDA, 1)); got != half {
		t.Errorf("cuda:1 ReservedBytes = %d, want %d", got, half)
	}
	if got := reservedBytesOf(t, ledger, HostRAMDeviceID); got != 256<<20 {
		t.Errorf("host-ram ReservedBytes = %d, want %d", got, 256<<20)
	}
	lease.Release()

	// Close releases BOTH GPU reservations: the ledger is provably clean.
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer closeCancel()
	if err := rt.sched.Close(closeCtx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertLedgerClean(t, ledger)
}

// hasFlagPair reports whether args contains flag immediately followed by
// value.
func hasFlagPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}

// TestPerSlotIdleTTL verifies per-slot idle-TTL independence: A (idle longer)
// unloads after IdleTTL while B (touched later) stays resident, and B then
// unloads on its OWN schedule — the slots never unload in lockstep.
func TestPerSlotIdleTTL(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 10 * time.Millisecond})
	entryA := ledgerEntry(t, ledgerWorkload(t, "ttl-a", "cpu", 4096), nil)
	entryB := ledgerEntry(t, ledgerWorkload(t, "ttl-b", "cpu", 4096), nil)
	rt, _ := testRouter(t, Config{
		MaxLoaded:    2,
		IdleTTL:      200 * time.Millisecond,
		MinResidency: 50 * time.Millisecond,
		LoadTimeout:  5 * time.Second,
	}, loader, entryA, entryB)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// A goes idle first.
	leaseA, err := rt.sched.Acquire(ctx, entryA)
	if err != nil {
		t.Fatalf("Acquire A: %v", err)
	}
	hA := loader.handle(0)
	leaseA.Release()

	// B loads and goes idle 250ms later (> IdleTTL): A's TTL window has
	// already expired while B's has just started.
	time.Sleep(250 * time.Millisecond)
	leaseB, err := rt.sched.Acquire(ctx, entryB)
	if err != nil {
		t.Fatalf("Acquire B: %v", err)
	}
	hB := loader.handle(1)
	leaseB.Release()

	// A unloads on its OWN TTL; B (touched later) stays resident.
	deadline := time.After(3 * time.Second)
	for rt.sched.statusFor(entryA) != StatusUnloaded {
		select {
		case <-deadline:
			t.Fatalf("A was not unloaded after IdleTTL (status %q)", rt.sched.statusFor(entryA))
		case <-time.After(10 * time.Millisecond):
		}
	}
	// statusFor reports "unloaded" the moment the slot is marked stopping;
	// the handle's terminal state follows asynchronously via the stop
	// goroutine — wait for it instead of racing it (the -race scheduler
	// delay made the immediate check flaky).
	waitHandleState(t, hA, adapters.StateStopped, 3*time.Second)
	if got := rt.sched.statusFor(entryB); got != StatusReady {
		t.Errorf("B status = %q while still within its own IdleTTL window, want ready", got)
	}
	if hB.State() != adapters.StateReady {
		t.Errorf("handle B state = %q, want ready", hB.State())
	}

	// B unloads independently afterwards.
	deadline = time.After(3 * time.Second)
	for rt.sched.statusFor(entryB) != StatusUnloaded {
		select {
		case <-deadline:
			t.Fatalf("B was not unloaded after its IdleTTL (status %q)", rt.sched.statusFor(entryB))
		case <-time.After(10 * time.Millisecond):
		}
	}
	waitHandleState(t, hB, adapters.StateStopped, 3*time.Second)
}

// waitHandleState polls a fake handle until it reaches the target state or
// the timeout expires. It bridges the asynchronous stop goroutine: a slot
// reports StatusUnloaded while slotStopping, before the handle finished
// its ready → stopping → stopped transition.
func waitHandleState(t *testing.T, h *fake.FakeHandle, want adapters.InstanceState, timeout time.Duration) {
	t.Helper()
	deadline := time.After(timeout)
	for h.State() != want {
		select {
		case <-deadline:
			t.Fatalf("handle state = %q, want %q (timed out after %s)", h.State(), want, timeout)
		case <-time.After(5 * time.Millisecond):
		}
	}
}
