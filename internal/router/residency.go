package router

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Residency defaults (ARCHITECTURE.md §9: "Default max-loaded=1 in v1",
// "unload idle engines after a configurable TTL (default 5 minutes)").
const (
	// DefaultMaxLoaded is the default number of resident workloads (v1: 1).
	DefaultMaxLoaded = 1
	// DefaultMaxQueueDepth bounds the number of queued waiters.
	DefaultMaxQueueDepth = 32
	// DefaultLoadTimeout bounds how long a waiter waits for cold-load
	// readiness before a 504 (generous enough for large cold models on
	// first disk read).
	DefaultLoadTimeout = 3 * time.Minute
	// DefaultOrphanLoadGrace keeps an in-flight cold load alive briefly
	// after its last waiter disconnects or times out (provided no other
	// workload group is waiting for the slot), so a retrying client joins
	// the already-loading or now-ready engine instead of killing it at 80%
	// and restarting from scratch.
	DefaultOrphanLoadGrace = 30 * time.Second
	// DefaultMinResidency amortizes engine starts: a resident is not
	// switched away from before this window elapses.
	DefaultMinResidency = 10 * time.Second
	// DefaultIdleTTL is how long an idle resident (no in-flight requests,
	// no waiters) stays loaded before being stopped.
	DefaultIdleTTL = 5 * time.Minute
	// DefaultShutdownTimeout bounds graceful engine shutdown.
	DefaultShutdownTimeout = 10 * time.Second
)

// Sentinel errors returned by Acquire.
var (
	// ErrQueueFull marks a full admission queue (mapped to HTTP 429).
	ErrQueueFull = errors.New("router: request queue is full")
	// ErrLoadTimeout marks an expired cold-load wait (mapped to HTTP 504).
	ErrLoadTimeout = errors.New("router: timed out waiting for engine readiness")
	// ErrRouterClosed marks acquisition after the router was closed.
	ErrRouterClosed = errors.New("router: router is shut down")
)

// Config configures the router and its multi-model residency scheduler
// (workstream 3E). Zero values fall back to the documented defaults; any
// MaxLoaded >= 1 is supported (ARCHITECTURE.md §11 Phase 3: "mixed workloads
// can coexist, drain and recover without double-booking reservations").
type Config struct {
	// MaxLoaded is the number of concurrently resident workloads. 0
	// selects DefaultMaxLoaded (1); any value >= 1 is allowed; negative
	// values are rejected.
	MaxLoaded int
	// MaxQueueDepth bounds queued waiters; exceeding it rejects with 429.
	MaxQueueDepth int
	// LoadTimeout bounds cold-load waiting per request (504 on expiry).
	LoadTimeout time.Duration
	// OrphanLoadGrace keeps an in-flight cold load alive for retries after
	// its last waiter disconnects/times out when no other workload group
	// is waiting for the slot (0 selects DefaultOrphanLoadGrace; negative
	// values cancel immediately on last-waiter departure).
	OrphanLoadGrace time.Duration
	// MinResidency is the minimum time a resident stays before it becomes
	// an eviction/drain candidate for another waiting workload group.
	MinResidency time.Duration
	// IdleTTL stops an idle resident engine after this duration (per slot).
	IdleTTL time.Duration
	// ShutdownTimeout bounds graceful engine shutdown on switch/close.
	ShutdownTimeout time.Duration
	// MaxRequestBodyBytes bounds one request body (default 16 MiB).
	MaxRequestBodyBytes int64
	// MaxConcurrentBodyBytes bounds total concurrent body memory
	// (default 64 MiB).
	MaxConcurrentBodyBytes int64
	// APIKey is the optional bearer API key protecting /v1/*.
	APIKey string
	// Host is the bind host; non-loopback hosts require APIKey.
	Host string

	// Ledger is the per-device capacity ledger (workstream 3D). When
	// non-nil, every load reserves its placement's allocations through the
	// ledger before loader.Start runs, and the reservation is held until
	// the process is fully reaped — zero double-booking, zero overlapping
	// VRAM allocations. When nil, scheduling is pure slot-count based
	// (the exact 1N single-resident behavior for MaxLoaded=1).
	Ledger *ResourceLedger
	// PlacementPolicy selects the multi-GPU placement policy (3F). Empty
	// selects PolicySingleFirst.
	PlacementPolicy PlacementPolicy
	// AllowedGPUs optionally pins placement to a subset of GPU indices
	// (empty = every GPU of the backend kind in the ledger).
	AllowedGPUs []int
}

// withDefaults validates and applies the documented defaults.
func (c Config) withDefaults() (Config, error) {
	if c.MaxLoaded == 0 {
		c.MaxLoaded = DefaultMaxLoaded
	}
	if c.MaxLoaded < 1 {
		return c, fmt.Errorf("router: MaxLoaded %d must be >= 1", c.MaxLoaded)
	}
	if c.MaxQueueDepth < 0 {
		return c, errors.New("router: MaxQueueDepth must be >= 0")
	}
	if c.MaxQueueDepth == 0 {
		c.MaxQueueDepth = DefaultMaxQueueDepth
	}
	if c.LoadTimeout <= 0 {
		c.LoadTimeout = DefaultLoadTimeout
	}
	if c.OrphanLoadGrace == 0 {
		c.OrphanLoadGrace = DefaultOrphanLoadGrace
	}
	if c.MinResidency <= 0 {
		c.MinResidency = DefaultMinResidency
	}
	if c.IdleTTL <= 0 {
		c.IdleTTL = DefaultIdleTTL
	}
	if c.ShutdownTimeout <= 0 {
		c.ShutdownTimeout = DefaultShutdownTimeout
	}
	if c.MaxRequestBodyBytes <= 0 {
		c.MaxRequestBodyBytes = DefaultMaxRequestBodyBytes
	}
	if c.MaxConcurrentBodyBytes <= 0 {
		c.MaxConcurrentBodyBytes = DefaultMaxConcurrentBodyBytes
	}
	if c.PlacementPolicy == "" {
		c.PlacementPolicy = PolicySingleFirst
	}
	if !validPlacementPolicy(c.PlacementPolicy) {
		return c, fmt.Errorf("router: placement policy %q must be \"single-first\", \"tensor-split\" or \"cpu-only\"", c.PlacementPolicy)
	}
	return c, nil
}

// Lease is one in-flight reference to a resident engine (ARCHITECTURE.md
// §9 step 4: "Acquire an in-flight reference atomically with the ready-state
// check"). The caller MUST Release the lease exactly when the proxied
// response — including the full lifetime of an SSE stream — completes,
// errors or the client disconnects. The scheduler never evicts or stops a
// resident while its in-flight count is above zero.
type Lease struct {
	workload    adapters.Workload // actual launch options and engine-side model ID
	s           *scheduler
	key         string
	handle      adapters.ProcessHandle
	endpoint    string
	releaseOnce sync.Once
}

// Endpoint returns the resident engine's base URL to proxy to.
func (l *Lease) Endpoint() string { return l.endpoint }

// Release drops one in-flight reference (idempotent). It is safe to call
// from any goroutine, including after the request has completed.
func (l *Lease) Release() {
	l.releaseOnce.Do(func() {
		l.s.releaseInFlight(l.key, l.handle)
	})
}

// ---------------------------------------------------------------------------
// Scheduler internals.
// ---------------------------------------------------------------------------

// slotState is the residency phase of one slot (workstream 3E: the single
// 1N slot becomes a map of independently scheduled slots keyed by
// ResidencyKey).
type slotState int

const (
	// slotLoading: one loader.Start in flight for the slot's group.
	slotLoading slotState = iota
	// slotReady: a ready resident engine serving requests.
	slotReady
	// slotStopping: intentional shutdown in progress; the slot (and its
	// ledger reservation) stays held until the process fully exits.
	slotStopping
)

// residentSlot is one scheduled workload: its residency key, the placement
// plan and ledger reservation backing it (when a ledger is configured), the
// process handle once ready, and the in-flight/drain bookkeeping.
type residentSlot struct {
	key   string
	state slotState
	// workload is the (possibly placement-translated) workload the engine
	// runs.
	workload adapters.Workload
	// reservation is the ledger reservation held from admission until the
	// process is reaped (nil when no ledger is configured).
	reservation *Reservation
	// group is the wait group whose load this slot is serving (set while
	// slotLoading).
	group *waitGroup
	// handle is the process handle (set once slotReady).
	handle adapters.ProcessHandle

	readyAt    time.Time
	lastUsedAt time.Time
	// idleSince is when the slot's in-flight count last dropped to zero
	// (the per-slot idle-TTL window start).
	idleSince           time.Time
	inFlight            int
	draining            bool
	exited              chan struct{}
	exitedOnce          sync.Once
	reservationReleased bool
}

// closeExited closes the slot's exited channel exactly once (idempotent).
func (sl *residentSlot) closeExited() { sl.exitedOnce.Do(func() { close(sl.exited) }) }

// waiter is one queued acquisition request.
type waiter struct {
	group    *waitGroup
	resultCh chan waiterResult // buffered(1): delivered exactly once
	done     bool              // delivered, timed out or disconnected
}

// waiterResult is the outcome delivered to one waiter.
type waiterResult struct {
	lease *Lease
	err   error
}

// waitGroup is the FIFO queue group for one residency key: all concurrent
// requests targeting the same key coalesce into ONE group and ONE shared
// loader.Start call (single-flight cold-load coalescing).
type waitGroup struct {
	key      string
	workload adapters.Workload
	// estimate is the advisory memory estimate used for placement:
	// CatalogEntry.MemoryEstimate when provided, else computed from the
	// workload on the fly (workstream 3E).
	estimate    hwdetect.MemoryEstimate
	waiters     []*waiter
	loadCtx     context.Context // canceled on Close, competing demand, or OrphanLoadGrace expiry
	cancel      context.CancelFunc
	orphanTimer *time.Timer // armed while slotLoading has 0 waiters and no competing group
	resolved    bool        // outcome delivered or the group was abandoned
}

// placementRequest builds the 3F placement request for the group's workload.
func (g *waitGroup) placementRequest(cfg Config) PlacementRequest {
	return PlacementRequest{
		Backend:     g.workload.Engine.Backend,
		Estimate:    g.estimate,
		Policy:      cfg.PlacementPolicy,
		AllowedGPUs: cfg.AllowedGPUs,
		LayerCount:  g.workload.ModelSet.Metadata.LayerCount,
	}
}

// scheduler is the multi-model admission scheduler (workstream 3E,
// ARCHITECTURE.md §9 + §11 Phase 3): bounded queue, per-key single-flight
// coalescing, in-flight refcounting, fairness by oldest waiting group,
// min-residency drain-before-switch, per-slot reservation-backed admission
// with minimal LRU eviction, slot reservation through shutdown, crash
// monitoring and per-slot idle-TTL unloading.
type scheduler struct {
	cfg     Config
	loader  adapters.WorkloadLoader
	ledger  *ResourceLedger // nil = pure slot-count scheduling
	metrics *routerMetrics  // shared router telemetry counters

	mu         sync.Mutex
	closed     bool
	slots      map[string]*residentSlot // keyed by ResidencyKey
	groups     []*waitGroup
	groupByKey map[string]*waitGroup
	history    map[string]ModelStatus // last terminal status per key (failed/unloaded)
	repump     *time.Timer            // delayed re-evaluation while MinResidency elapses
	closeCh    chan struct{}
	idleReset  chan struct{}
}

// newScheduler validates the config, applies defaults and starts the idle
// monitor. The metrics counter set is shared with the owning Router
// (nil-safe: a private set is used when none is supplied). Callers must
// Close it.
func newScheduler(cfg Config, loader adapters.WorkloadLoader, metrics *routerMetrics) (*scheduler, error) {
	if loader == nil {
		return nil, errors.New("router: a workload loader is required")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, err
	}
	if metrics == nil {
		metrics = &routerMetrics{}
	}
	s := &scheduler{
		cfg:        cfg,
		loader:     loader,
		ledger:     cfg.Ledger,
		metrics:    metrics,
		slots:      map[string]*residentSlot{},
		groupByKey: map[string]*waitGroup{},
		history:    map[string]ModelStatus{},
		closeCh:    make(chan struct{}),
		idleReset:  make(chan struct{}, 1),
	}
	go s.idleMonitor()
	return s, nil
}

// Acquire obtains one in-flight reference for the entry's workload
// (ARCHITECTURE.md §9 steps 3–4). Fast path: a ready resident slot matching
// the workload's ResidencyKey that is not draining is admitted atomically.
// Otherwise the request joins (or creates) its key's FIFO wait group; N
// concurrent requests for the same key coalesce into ONE shared
// loader.Start. The call blocks until the engine is ready, the request
// context is canceled, or LoadTimeout expires.
func (s *scheduler) Acquire(ctx context.Context, entry CatalogEntry) (*Lease, error) {
	key := entry.Workload.ResidencyKey()

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, ErrRouterClosed
	}
	// Fast path: slot matches, ready, not draining → atomic inFlight++.
	if slot, ok := s.slots[key]; ok && slot.state == slotReady && !slot.draining {
		slot.inFlight++
		slot.lastUsedAt = time.Now()
		slot.idleSince = time.Time{}
		lease := &Lease{workload: slot.workload, s: s, key: key, handle: slot.handle, endpoint: slot.handle.Endpoint()}
		s.mu.Unlock()
		return lease, nil
	}
	// Bounded queue: reject when queued waiters are at the depth limit.
	if s.queuedCountLocked() >= s.cfg.MaxQueueDepth {
		s.mu.Unlock()
		s.metrics.queueRejects.Add(1)
		return nil, ErrQueueFull
	}
	g := s.groupByKey[key]
	if g == nil {
		g = &waitGroup{key: key, workload: entry.Workload, estimate: s.estimateFor(entry)}
		s.groupByKey[key] = g
		s.groups = append(s.groups, g)
	} else if g.orphanTimer != nil {
		// A retrying request rescued an in-flight orphaned load during its
		// grace window: disarm the timer so the load continues cleanly.
		g.orphanTimer.Stop()
		g.orphanTimer = nil
	}
	w := &waiter{group: g, resultCh: make(chan waiterResult, 1)}
	g.waiters = append(g.waiters, w)
	s.pumpLocked()
	s.mu.Unlock()

	timer := time.NewTimer(s.cfg.LoadTimeout)
	defer timer.Stop()
	select {
	case res := <-w.resultCh:
		if res.err != nil {
			return nil, res.err
		}
		return res.lease, nil
	case <-ctx.Done():
		s.dropWaiter(w)
		// A lease may have been delivered concurrently just before the
		// disconnect was observed: reclaim it so inFlight never leaks.
		select {
		case res := <-w.resultCh:
			if res.lease != nil {
				res.lease.Release()
			}
		default:
		}
		return nil, ctx.Err()
	case <-timer.C:
		s.dropWaiter(w)
		select {
		case res := <-w.resultCh:
			if res.lease != nil {
				res.lease.Release()
			}
		default:
		}
		return nil, ErrLoadTimeout
	}
}

// estimateFor resolves the advisory memory estimate for one catalog entry:
// the entry's explicit MemoryEstimate when provided, else the on-the-fly
// estimate from the workload (weights + KV cache + compute buffers + driver
// context, ARCHITECTURE.md §8).
func (s *scheduler) estimateFor(entry CatalogEntry) hwdetect.MemoryEstimate {
	if entry.MemoryEstimate != nil {
		return *entry.MemoryEstimate
	}
	return estimateWorkloadMemory(entry.Workload)
}

// estimateWorkloadMemory computes the advisory memory estimate of a workload
// from its members and parsed metadata (the resolver's stage-2 arithmetic,
// ARCHITECTURE.md §8).
func estimateWorkloadMemory(w adapters.Workload) hwdetect.MemoryEstimate {
	var weights uint64
	for _, m := range w.Members {
		if m.Size > 0 {
			weights += uint64(m.Size)
		}
	}
	return hwdetect.EstimateWorkloadMemory(weights, w.ModelSet.Metadata, w.Options, w.Engine.Backend)
}

// queuedCountLocked returns the total number of queued (not yet admitted)
// waiters. The caller must hold s.mu.
func (s *scheduler) queuedCountLocked() int {
	total := 0
	for _, g := range s.groups {
		total += len(g.waiters)
	}
	return total
}

// pumpLocked drives the admission state machine. The caller must hold s.mu.
// It is invoked after every state change; it never blocks.
//
// Each cycle first admits every group whose key has a ready, non-draining
// slot (a ready slot already holds its capacity, so admitting it never
// steals resources from a waiting group), then starts loads for the
// remaining waiting groups in FIFO order — oldest first — while capacity
// and the reservation-through-reap rule allow. Eviction decisions are
// therefore always made for the oldest waiting group first (1N fairness),
// while MaxLoaded > 1 admits distinct workloads concurrently.
func (s *scheduler) pumpLocked() {
	if s.closed {
		return
	}
	// Drain progression first: a draining slot with no in-flight requests
	// is stopped now (never killing a live stream).
	s.progressDrainsLocked()
	for {
		progressed := false
		// 1. Admit every group with a ready, non-draining slot, and abort
		// any orphaned loading group immediately if a competing workload
		// group now needs capacity.
		for _, g := range append([]*waitGroup(nil), s.groups...) {
			if len(g.waiters) == 0 {
				if slot, ok := s.slots[g.key]; ok && slot.state == slotLoading && slot.group == g && !g.resolved {
					if s.hasCompetingWaitersLocked(g.key) {
						s.abortLoadingGroupLocked(g)
						progressed = true
					}
					continue // keep orphaned loading group alive during OrphanLoadGrace
				}
				s.removeGroupLocked(g)
				progressed = true
				continue
			}
			if slot, ok := s.slots[g.key]; ok && slot.state == slotReady && !slot.draining {
				s.admitGroupLocked(slot, g)
				progressed = true
			}
		}
		// 2. Start loads for waiting groups without slots, oldest first.
		// While ANY slot is mid-shutdown its reservation (and the VRAM it
		// backs) is held until the process is fully reaped: no new load may
		// start overlapping it (zero double-booking). The reaps re-pump.
		if !s.anySlotStoppingLocked() {
			for _, g := range append([]*waitGroup(nil), s.groups...) {
				if len(g.waiters) == 0 {
					continue
				}
				if _, ok := s.slots[g.key]; ok {
					continue // loading, stopping or draining: held
				}
				if s.tryAdmitLocked(g) {
					progressed = true
					break // re-evaluate from the oldest group
				}
			}
		}
		if !progressed {
			return
		}
	}
}

// anySlotStoppingLocked reports whether any slot is mid-shutdown. The caller
// must hold s.mu.
func (s *scheduler) anySlotStoppingLocked() bool {
	for _, slot := range s.slots {
		if slot.state == slotStopping {
			return true
		}
	}
	return false
}

// progressDrainsLocked stops every draining slot whose in-flight count has
// dropped to zero (ARCHITECTURE.md §9: "Drain existing streams before
// switching"). The caller must hold s.mu.
func (s *scheduler) progressDrainsLocked() {
	for _, slot := range s.slots {
		if slot.state == slotReady && slot.draining && slot.inFlight == 0 {
			s.beginStopLocked(slot)
		}
	}
}

// tryAdmitLocked attempts to admit one waiting group by starting its load:
// directly when a slot is free (and, with a ledger, when the placement
// reserves cleanly), otherwise through minimal LRU eviction, slot draining
// or — for a demonstrably impossible placement — an immediate actionable
// failure. It reports whether it changed state (started a load, began
// stopping victims, marked a drain or failed the group). The caller must
// hold s.mu.
func (s *scheduler) tryAdmitLocked(g *waitGroup) bool {
	if s.ledger == nil {
		if len(s.slots) < s.cfg.MaxLoaded {
			s.beginLoadLocked(g, g.workload, nil)
			return true
		}
		return s.evictSlotsLocked()
	}
	return s.tryAdmitLedgerLocked(g)
}

// tryAdmitLedgerLocked is the reservation-backed admission path (workstream
// 3E): plan against the current free capacity and reserve atomically; when
// capacity or the slot limit blocks the start, check demonstrable
// impossibility (fail fast), otherwise evict the minimal LRU prefix of idle
// victims or drain eligible active slots. The caller must hold s.mu.
func (s *scheduler) tryAdmitLedgerLocked(g *waitGroup) bool {
	req := g.placementRequest(s.cfg)

	// 1. Direct attempt: plan against CURRENT free capacity and reserve.
	if len(s.slots) < s.cfg.MaxLoaded {
		if plan, err := PlanPlacement(s.ledger, req); err == nil {
			if s.startWithPlanLocked(g, plan) {
				return true
			}
		}
	}

	// 2. Capacity plan against TOTAL usable capacity (reservations
	//    ignored): demonstrable impossibility fails fast with an actionable
	//    error — never evicting healthy residents, never waiting out
	//    LoadTimeout (ARCHITECTURE.md §8: preflight is advisory EXCEPT for
	//    demonstrable impossibility).
	capPlan, err := PlanPlacementForCapacity(s.ledger, req)
	if err != nil {
		s.history[g.key] = StatusFailed
		s.failGroupLocked(g, fmt.Errorf("%w: %v", ErrPlacementImpossible, err))
		return true
	}

	// The capacity plan fits right now (a concurrent reservation freed up
	// or the direct attempt raced): start with it.
	if len(s.slots) < s.cfg.MaxLoaded && s.startWithPlanLocked(g, capPlan) {
		return true
	}

	// 3. Minimal LRU eviction: the minimal prefix of idle victims whose
	//    release makes the capacity plan fit (CanFitWithEviction is a pure
	//    simulation; the victims' reservations stay held until reaped).
	victims := s.idleVictimsLocked()
	victimIDs := make([]string, 0, len(victims))
	for _, v := range victims {
		victimIDs = append(victimIDs, v.reservation.ID)
	}
	prefix, ok := s.ledger.CanFitWithEviction(capPlan.Allocations, victimIDs)
	if !ok {
		// Even every idle victim is not enough: the remaining reservations
		// belong to active or not-yet-eligible slots. Drain them fairly.
		return s.makeRoomLocked()
	}
	if len(prefix) == 0 && len(s.slots) >= s.cfg.MaxLoaded {
		// Capacity fits without eviction but the slot limit is full: free
		// at least the LRU-oldest idle slot.
		if len(victims) == 0 {
			return s.makeRoomLocked()
		}
		prefix = []string{victims[0].reservation.ID}
	}
	stopped := false
	for _, id := range prefix {
		if slot := s.slotByReservationID(id); slot != nil && slot.state == slotReady {
			// Hold the reservation until Stop finishes & the process is
			// reaped (zero overlapping VRAM allocations).
			s.beginStopLocked(slot)
			stopped = true
		}
	}
	if stopped {
		// The reaps re-pump the scheduler: TryReserve then books the
		// waiting workload cleanly.
		return true
	}
	return s.makeRoomLocked()
}

// startWithPlanLocked reserves the plan's allocations and starts the load
// when the reservation commits atomically. It returns false (leaving the
// scheduler unchanged) when the reservation is rejected. The caller must
// hold s.mu.
func (s *scheduler) startWithPlanLocked(g *waitGroup, plan PlacementPlan) bool {
	res, err := s.ledger.TryReserve(g.key, plan.Allocations)
	if err != nil {
		return false
	}
	wl, err := translatePlacement(g.workload, plan)
	if err != nil {
		// Untranslatable placement: release immediately and fail the group.
		s.ledger.Release(res.ID)
		s.history[g.key] = StatusFailed
		s.failGroupLocked(g, err)
		return true
	}
	s.beginLoadLocked(g, wl, res)
	return true
}

// translatePlacement applies the placement plan to a COPY of the workload's
// runtime options (ApplyPlacementToOptions never mutates the base).
func translatePlacement(w adapters.Workload, plan PlacementPlan) (adapters.Workload, error) {
	opts, err := ApplyPlacementToOptions(w.Engine.Adapter, w.Options, plan)
	if err != nil {
		return adapters.Workload{}, err
	}
	out := w
	out.Options = opts
	return out, nil
}

// evictSlotsLocked is the pure slot-count eviction path (no ledger): free
// the minimal number of idle LRU slots so the oldest waiting group fits
// under MaxLoaded. The caller must hold s.mu.
func (s *scheduler) evictSlotsLocked() bool {
	need := len(s.slots) - s.cfg.MaxLoaded + 1
	victims := s.idleVictimsLocked()
	if len(victims) >= need {
		for _, v := range victims[:need] {
			s.beginStopLocked(v)
		}
		return true
	}
	return s.makeRoomLocked()
}

// idleVictimsLocked returns every slot eligible for eviction — ready, idle
// (in-flight == 0), past MinResidency and not already draining — sorted LRU
// (lastUsedAt ascending, key tie-break for determinism). The caller must
// hold s.mu.
func (s *scheduler) idleVictimsLocked() []*residentSlot {
	var out []*residentSlot
	for _, slot := range s.slots {
		if slot.state != slotReady || slot.draining || slot.inFlight > 0 {
			continue
		}
		if s.ledger != nil && slot.reservation == nil {
			continue
		}
		if !s.minResidencyElapsedLocked(slot) {
			continue
		}
		out = append(out, slot)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].lastUsedAt.Equal(out[j].lastUsedAt) {
			return out[i].key < out[j].key
		}
		return out[i].lastUsedAt.Before(out[j].lastUsedAt)
	})
	return out
}

// slotByReservationID finds the slot holding the given reservation.
func (s *scheduler) slotByReservationID(id string) *residentSlot {
	for _, slot := range s.slots {
		if slot.reservation != nil && slot.reservation.ID == id {
			return slot
		}
	}
	return nil
}

// minResidencyElapsedLocked reports whether the slot has lived long enough
// to become an eviction/drain candidate.
func (s *scheduler) minResidencyElapsedLocked(slot *residentSlot) bool {
	return time.Since(slot.readyAt) >= s.cfg.MinResidency
}

// makeRoomLocked marks every MinResidency-eligible ready slot as draining
// (never killing an in-flight stream: new requests for it queue fairly while
// its streams drain) and arms a delayed re-evaluation so a MinResidency
// expiry is never missed. It then stops every newly drained idle slot
// immediately. The scheduler wakes as soon as an in-flight count hits zero
// (releaseInFlight) or the timer fires. It reports whether it marked any
// slot. The caller must hold s.mu.
func (s *scheduler) makeRoomLocked() bool {
	marked := false
	var minRemaining time.Duration
	armedAny := false
	for _, slot := range s.slots {
		if slot.state != slotReady || slot.draining {
			continue
		}
		if s.minResidencyElapsedLocked(slot) {
			slot.draining = true
			marked = true
			continue
		}
		remaining := s.cfg.MinResidency - time.Since(slot.readyAt)
		if remaining < 0 {
			remaining = 0
		}
		if !armedAny || remaining < minRemaining {
			minRemaining = remaining
			armedAny = true
		}
	}
	if armedAny {
		s.armRepumpLocked(minRemaining)
	}
	// Stop newly drained idle slots now (their reservation frees for the
	// waiting group); active ones stop when their streams drain.
	s.progressDrainsLocked()
	return marked
}

// armRepumpLocked schedules one delayed pumpLocked re-evaluation after d
// (used while MinResidency elapses). Stale timers are harmless: each firing
// only re-runs the idempotent state machine. The caller must hold s.mu.
func (s *scheduler) armRepumpLocked(d time.Duration) {
	if d <= 0 {
		d = time.Millisecond
	}
	if s.repump != nil {
		s.repump.Stop()
	}
	s.repump = time.AfterFunc(d, func() {
		s.mu.Lock()
		s.pumpLocked()
		s.mu.Unlock()
	})
}

// beginLoadLocked starts the single shared cold load for one group, creating
// its slot (and booking the ledger reservation up front when configured).
// The caller must hold s.mu.
func (s *scheduler) beginLoadLocked(g *waitGroup, wl adapters.Workload, res *Reservation) {
	g.loadCtx, g.cancel = context.WithCancel(context.Background())
	s.metrics.coldLoads.Add(1)
	slot := &residentSlot{
		key:         g.key,
		state:       slotLoading,
		workload:    wl,
		reservation: res,
		group:       g,
		readyAt:     time.Now(),
		lastUsedAt:  time.Now(),
		exited:      make(chan struct{}),
	}
	s.slots[g.key] = slot
	go s.runLoad(slot, g)
}

// runLoad invokes the ONE loader.Start shared by all of the group's
// waiters and installs the resulting resident, or fails the group. Every
// exit path releases the ledger reservation before the waiters are woken.
func (s *scheduler) runLoad(slot *residentSlot, g *waitGroup) {
	h, err := s.loader.Start(g.loadCtx, slot.workload)
	if err != nil {
		// Telemetry: every loader.Start failure or abort counts (the
		// waiters still receive the classified outcome below).
		s.metrics.loadFailures.Add(1)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if g.resolved {
		// All waiters left before the outcome arrived (disconnect or
		// timeout hygiene) or Close aborted the load: the load context was
		// canceled. Tear down any handle that still materialized
		// SYNCHRONOUSLY so the slot is fully reserved through shutdown —
		// the next workload never overlaps a dying process — and release
		// the reservation immediately.
		if err == nil && h != nil {
			_ = h.Stop(context.Background())
		}
		s.detachSlotLocked(slot)
		s.pumpLocked()
		return
	}
	g.resolved = true
	if g.orphanTimer != nil {
		g.orphanTimer.Stop()
		g.orphanTimer = nil
	}
	if g.cancel != nil {
		g.cancel() // release the load context resources
	}
	if err != nil {
		// Failed cold load: release the reservation BEFORE failing the
		// waiters (ReservedBytes returns cleanly to its pre-attempt state).
		s.history[g.key] = StatusFailed
		s.detachSlotLocked(slot)
		s.failGroupLocked(g, err)
		s.pumpLocked()
		return
	}
	if s.closed {
		// Shutdown raced the load: do not install a new resident.
		_ = h.Stop(context.Background())
		s.detachSlotLocked(slot)
		s.pumpLocked()
		return
	}
	// Install the resident and admit every waiter with the shared outcome.
	// If the load finished during OrphanLoadGrace with zero waiters, start
	// its idle-TTL clock immediately so it stays warm for incoming retries
	// and unloads cleanly after IdleTTL if nobody arrives.
	slot.handle = h
	slot.readyAt = time.Now()
	slot.lastUsedAt = slot.readyAt
	slot.idleSince = slot.readyAt
	slot.state = slotReady
	s.admitGroupLocked(slot, g)
	if slot.inFlight == 0 {
		select {
		case s.idleReset <- struct{}{}:
		default:
		}
	}
	go s.watchExit(slot)
	s.pumpLocked()
}

// admitGroupLocked hands one in-flight lease to every pending waiter of the
// group and removes the group. The caller must hold s.mu.
func (s *scheduler) admitGroupLocked(slot *residentSlot, g *waitGroup) {
	now := time.Now()
	for _, w := range g.waiters {
		if w.done {
			continue
		}
		w.done = true
		slot.inFlight++
		slot.lastUsedAt = now
		slot.idleSince = time.Time{}
		lease := &Lease{workload: slot.workload, s: s, key: slot.key, handle: slot.handle, endpoint: slot.handle.Endpoint()}
		w.resultCh <- waiterResult{lease: lease} // buffered(1): never blocks
	}
	s.removeGroupLocked(g)
}

// failGroupLocked delivers err to every pending waiter of the group and
// removes it. The caller must hold s.mu.
func (s *scheduler) failGroupLocked(g *waitGroup, err error) {
	for _, w := range g.waiters {
		if w.done {
			continue
		}
		w.done = true
		w.resultCh <- waiterResult{err: err} // buffered(1): never blocks
	}
	s.removeGroupLocked(g)
}

// dropWaiter removes one disconnected/timed-out waiter. It removes ONLY
// that waiter: a shared load stays alive while other waiters still need it.
// When the last waiter leaves a loading group:
//   - if a competing workload group is waiting for a slot OR OrphanLoadGrace
//     is disabled (< 0), the load is canceled immediately;
//   - otherwise the load keeps running for up to OrphanLoadGrace so a
//     retrying client can coalesce onto the already-loading (or newly ready)
//     engine instead of killing it mid-load and restarting from 0%.
func (s *scheduler) dropWaiter(w *waiter) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if w.done {
		return
	}
	w.done = true
	g := w.group
	for i, ww := range g.waiters {
		if ww == w {
			g.waiters = append(g.waiters[:i], g.waiters[i+1:]...)
			break
		}
	}
	if len(g.waiters) == 0 {
		if slot, ok := s.slots[g.key]; ok && slot.state == slotLoading && slot.group == g && !g.resolved {
			if s.cfg.OrphanLoadGrace < 0 || s.hasCompetingWaitersLocked(g.key) {
				s.abortLoadingGroupLocked(g)
			} else if g.orphanTimer == nil {
				g.orphanTimer = time.AfterFunc(s.cfg.OrphanLoadGrace, func() {
					s.onOrphanTimeout(g)
				})
			}
		} else {
			s.removeGroupLocked(g)
		}
	}
	s.pumpLocked()
}

// hasCompetingWaitersLocked reports whether any group for a key other than
// excludeKey currently has at least one active waiter. The caller must hold
// s.mu.
func (s *scheduler) hasCompetingWaitersLocked(excludeKey string) bool {
	for _, other := range s.groups {
		if other.key != excludeKey && len(other.waiters) > 0 {
			return true
		}
	}
	return false
}

// abortLoadingGroupLocked marks a loading group resolved/abandoned, stops
// any orphan timer, cancels its load context and detaches it from the
// queue. The caller must hold s.mu.
func (s *scheduler) abortLoadingGroupLocked(g *waitGroup) {
	if g.orphanTimer != nil {
		g.orphanTimer.Stop()
		g.orphanTimer = nil
	}
	g.resolved = true
	if g.cancel != nil {
		g.cancel()
	}
	s.removeGroupLocked(g)
}

// onOrphanTimeout cancels an orphaned loading group if OrphanLoadGrace
// elapsed with no retry arriving and the load still unfinished.
func (s *scheduler) onOrphanTimeout(g *waitGroup) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || g.resolved || len(g.waiters) > 0 {
		return
	}
	s.abortLoadingGroupLocked(g)
	s.pumpLocked()
}

// removeGroupLocked detaches a group from the queue. The caller must hold
// s.mu.
func (s *scheduler) removeGroupLocked(g *waitGroup) {
	if s.groupByKey[g.key] == g {
		delete(s.groupByKey, g.key)
	}
	for i, gg := range s.groups {
		if gg == g {
			s.groups = append(s.groups[:i], s.groups[i+1:]...)
			break
		}
	}
}

// beginStopLocked initiates an intentional shutdown of one slot while
// KEEPING its residency slot and ledger reservation held: loader.Start for
// the next workload only runs after the old process has completely exited
// and its reservation released (no overlapping VRAM allocations). The exit
// watcher frees the slot. The caller must hold s.mu.
func (s *scheduler) beginStopLocked(slot *residentSlot) {
	slot.state = slotStopping
	// Telemetry: every scheduler-initiated resident stop counts as an
	// eviction (minimal-LRU eviction, drain-before-switch or idle-TTL
	// unload). Graceful router Close stops handles directly and never
	// inflates this counter.
	s.metrics.evictions.Add(1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), s.cfg.ShutdownTimeout)
		defer cancel()
		_ = slot.handle.Stop(ctx) // the exit watcher observes the exit via Wait()
	}()
}

// watchExit monitors one slot's process exit (ARCHITECTURE.md §9: crash
// monitoring). An unexpected crash records failed status; an intentional
// shutdown records unloaded; BOTH release the slot's reservation only AFTER
// the process was fully reaped and free the slot so the next waiting group
// can load.
func (s *scheduler) watchExit(slot *residentSlot) {
	result := <-slot.handle.Wait()
	s.mu.Lock()
	if cur, ok := s.slots[slot.key]; ok && cur == slot {
		if result.Intentional {
			s.history[slot.key] = StatusUnloaded
		} else {
			s.history[slot.key] = StatusFailed
		}
		// Release ONLY after the process reaped: the reservation held the
		// VRAM budget through shutdown.
		s.releaseReservationLocked(slot)
		delete(s.slots, slot.key)
		s.pumpLocked()
	}
	s.mu.Unlock()
	slot.closeExited()
}

// detachSlotLocked removes a slot that never became ready (aborted or failed
// load): releasing its reservation immediately and closing its exited
// channel exactly once. The caller must hold s.mu.
func (s *scheduler) detachSlotLocked(slot *residentSlot) {
	if cur, ok := s.slots[slot.key]; ok && cur == slot {
		delete(s.slots, slot.key)
	}
	s.releaseReservationLocked(slot)
	slot.closeExited()
}

// releaseReservationLocked releases the slot's ledger reservation exactly
// once (idempotent; safe from every exit path). The caller must hold s.mu.
func (s *scheduler) releaseReservationLocked(slot *residentSlot) {
	if slot.reservation == nil || slot.reservationReleased {
		return
	}
	slot.reservationReleased = true
	if s.ledger != nil {
		s.ledger.Release(slot.reservation.ID)
	}
	slot.reservation = nil
}

// releaseInFlight drops one in-flight reference when the full response (or
// SSE stream) completes, errors or the client disconnects, and re-runs the
// admission state machine (a drained resident may switch now).
func (s *scheduler) releaseInFlight(key string, h adapters.ProcessHandle) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot, ok := s.slots[key]; ok && slot.state == slotReady && slot.handle == h {
		if slot.inFlight > 0 {
			slot.inFlight--
		}
		if slot.inFlight == 0 {
			slot.idleSince = time.Now()
			select {
			case s.idleReset <- struct{}{}:
			default:
			}
		}
		s.pumpLocked()
	}
}

// idleMonitor evaluates idle unloading periodically AND whenever a slot's
// in-flight count drops to zero (idleReset). The per-slot decision lives in
// checkIdle (per-slot idleSince vs IdleTTL); the monitor only paces the
// evaluations — resetting a shared timer per event would make every slot
// expire in lockstep instead of independently.
func (s *scheduler) idleMonitor() {
	ticker := time.NewTicker(s.cfg.IdleTTL)
	defer ticker.Stop()
	for {
		select {
		case <-s.closeCh:
			return
		case <-s.idleReset:
			s.checkIdle()
		case <-ticker.C:
			s.checkIdle()
		}
	}
}

// checkIdle performs one per-slot idle-unload evaluation: every idle slot
// independently unloads after IdleTTL without touching other active
// resident slots.
func (s *scheduler) checkIdle() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	for _, slot := range s.slots {
		if slot.state != slotReady || slot.draining || slot.inFlight > 0 {
			continue
		}
		if _, waiting := s.groupByKey[slot.key]; waiting {
			continue
		}
		if slot.idleSince.IsZero() || time.Since(slot.idleSince) < s.cfg.IdleTTL {
			continue
		}
		s.beginStopLocked(slot)
	}
}

// statusFor reports the availability status of one catalog entry
// (ARCHITECTURE.md §9: missing, downloading, loading, ready, unloaded or
// failed) across multiple concurrent resident slots. It never exposes
// filesystem paths.
func (s *scheduler) statusFor(entry CatalogEntry) ModelStatus {
	if entry.Downloading {
		return StatusDownloading
	}
	if !entry.Provisioned {
		if entry.ProvisionError != "" {
			return StatusFailed
		}
		return StatusMissing
	}
	key := entry.Workload.ResidencyKey()
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot, ok := s.slots[key]; ok {
		switch slot.state {
		case slotLoading:
			return StatusLoading
		case slotReady:
			return StatusReady
		case slotStopping:
			return StatusUnloaded
		}
	}
	if st, ok := s.history[key]; ok {
		return st
	}
	return StatusUnloaded
}

// Close gracefully stops every resident and loading slot concurrently,
// waits for all processes to be reaped, releases ALL ledger reservations
// (ledger.InvariantCheck() == nil, ReservedBytes == 0) and rejects queued
// waiters. It honors ctx cancellation and bounds each engine shutdown with
// ShutdownTimeout.
func (s *scheduler) Close(ctx context.Context) error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	if s.repump != nil {
		s.repump.Stop()
		s.repump = nil
	}
	// Reject all queued waiters.
	groups := s.groups
	s.groups = nil
	s.groupByKey = map[string]*waitGroup{}
	for _, g := range groups {
		s.failGroupLocked(g, ErrRouterClosed)
	}
	// Collect every slot and abort every in-flight shared load: the runLoad
	// cleanup path tears down any materialized handle synchronously and
	// releases the reservation.
	slots := make([]*residentSlot, 0, len(s.slots))
	for _, slot := range s.slots {
		if slot.state == slotLoading && slot.group != nil {
			if slot.group.orphanTimer != nil {
				slot.group.orphanTimer.Stop()
				slot.group.orphanTimer = nil
			}
			slot.group.resolved = true
			if slot.group.cancel != nil {
				slot.group.cancel()
			}
		}
		slots = append(slots, slot)
	}
	s.mu.Unlock()

	close(s.closeCh) // stop the idle monitor

	// Stop every resident handle concurrently (idempotent; the exit
	// watchers observe the exits via Wait()).
	var wg sync.WaitGroup
	for _, slot := range slots {
		if slot.handle == nil {
			continue
		}
		wg.Add(1)
		go func(sl *residentSlot) {
			defer wg.Done()
			stopCtx, cancel := context.WithTimeout(ctx, s.cfg.ShutdownTimeout)
			defer cancel()
			_ = sl.handle.Stop(stopCtx)
		}(slot)
	}

	// Wait for every slot to be fully reaped (its exited channel closes
	// only after the process exited AND its reservation was released).
	for _, slot := range slots {
		select {
		case <-slot.exited:
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(s.cfg.ShutdownTimeout):
			return fmt.Errorf("router: resident engine did not exit within %s", s.cfg.ShutdownTimeout)
		}
	}
	wg.Wait()

	// Defensive: release any reservation still held (idempotent) so the
	// ledger is provably clean after Close.
	if s.ledger != nil {
		for _, slot := range slots {
			s.mu.Lock()
			s.releaseReservationLocked(slot)
			s.mu.Unlock()
		}
	}
	return nil
}
