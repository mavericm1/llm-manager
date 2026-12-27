package router

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Residency defaults (ARCHITECTURE.md §9: "Default max-loaded=1 in v1",
// "unload idle engines after a configurable TTL (default 5 minutes)").
const (
	// DefaultMaxLoaded is the default number of resident workloads (v1: 1).
	DefaultMaxLoaded = 1
	// DefaultMaxQueueDepth bounds the number of queued waiters.
	DefaultMaxQueueDepth = 32
	// DefaultLoadTimeout bounds waits for engine readiness or a free
	// parallel slot before a 504 (generous enough for large cold models on
	// first disk read).
	DefaultLoadTimeout = 7 * time.Minute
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
	// ErrQueueTimeout marks a wait for a busy resident's parallel slots.
	ErrQueueTimeout = errors.New("router: timed out waiting for a free request slot")
	// ErrLoadTimeout marks an expired cold-load wait (mapped to HTTP 504).
	ErrLoadTimeout = errors.New("router: timed out waiting for engine readiness")
	// ErrModelVerification marks a linked model that failed its launch check.
	ErrModelVerification = errors.New("router: linked model verification failed")
	// ErrRouterClosed marks acquisition after the router was closed.
	ErrRouterClosed = errors.New("router: router is shut down")
)

// Config configures the router and its multi-model residency scheduler
// (workstream 3E). Zero values fall back to the documented defaults; any
// MaxLoaded >= 1 is supported (ARCHITECTURE.md §11 Phase 3: "mixed workloads
// can coexist, drain and recover without double-booking reservations").
type Config struct {
	Cluster ClusterConfig
	// MaxLoaded is the number of concurrently resident workloads. 0
	// selects DefaultMaxLoaded (1); any value >= 1 is allowed; negative
	// values are rejected.
	MaxLoaded int
	// MaxQueueDepth bounds queued waiters; exceeding it rejects with 429.
	MaxQueueDepth int
	// LoadTimeout bounds engine readiness and parallel slot waiting per request (504 on expiry).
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
	workload     adapters.Workload // actual launch options and engine-side model ID
	s            *scheduler
	key          string
	handle       adapters.ProcessHandle
	endpoint     string
	origin       string
	directWorker bool
	releaseOnce  sync.Once
}

// Endpoint returns the resident engine's base URL to proxy to.
func (l *Lease) Endpoint() string { return l.endpoint }

// Release drops one in-flight reference (idempotent). It is safe to call
// from any goroutine, including after the request has completed.
func (l *Lease) Release() {
	l.releaseOnce.Do(func() {
		l.s.releaseInFlight(l.key, l.handle, l.directWorker, l.origin)
	})
}

// A listener can disappear before the process waiter finishes cleaning up.
// Stop granting leases before Release wakes queued requests. Existing streams
// drain normally and watchExit still owns the reservation until the child exits.
func (l *Lease) markUnreachable() {
	s := l.s
	s.mu.Lock()
	defer s.mu.Unlock()
	slot := s.slots[l.key]
	if slot != nil && slot.handle == l.handle {
		s.markUnreachableLocked(slot)
	}
}

func (s *scheduler) markUnreachableLocked(slot *residentSlot) {
	if slot.state != slotReady || slot.unreachable {
		return
	}
	slot.unreachable = true
	slot.draining = true
	s.failNoAutoloadLocked(slot.key)
	s.notifyChange()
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
	// exclusiveAll marks a slot that cannot coexist with any other
	// resident, loading or stopping slot.
	exclusiveAll bool

	readyAt    time.Time
	lastUsedAt time.Time
	// idleSince is when the slot's in-flight count last dropped to zero
	// (the per-slot idle-TTL window start).
	idleSince           time.Time
	inFlight            int
	byOrigin            map[string]int
	directInFlight      int // subset from clients connecting directly to a worker
	draining            bool
	unreachable         bool           // listener lost before process exit was reported
	listenerCheck       *listenerCheck // shared by concurrent disconnects, protected by scheduler.mu
	exited              chan struct{}
	exitedOnce          sync.Once
	reservationReleased bool
}

// closeExited closes the slot's exited channel exactly once (idempotent).
func (sl *residentSlot) closeExited() { sl.exitedOnce.Do(func() { close(sl.exited) }) }

// isReady reports whether the slot is ready and accepting new requests.
func (sl *residentSlot) isReady() bool {
	return sl != nil && sl.state == slotReady && !sl.draining
}

// hasCapacity reports whether the slot can admit another concurrent request.
// A nonpositive ParallelSlots leaves concurrency control to the engine.
func (sl *residentSlot) hasCapacity() bool {
	// A concurrent lease may finish while failed streams are checking the
	// listener. Keep both fast-path admissions and queued jobs off it.
	if sl.listenerCheck != nil {
		return false
	}
	limit := sl.workload.Options.ParallelSlots
	return limit <= 0 || sl.inFlight < limit
}

// waiter is one queued acquisition request.
type waiter struct {
	origin       string
	directWorker bool
	noAutoload   bool // may wait for capacity only while the engine stays loaded
	group        *waitGroup
	resultCh     chan waiterResult // buffered(1): delivered exactly once
	done         bool              // delivered, timed out or disconnected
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
	estimate           hwdetect.MemoryEstimate
	exclusiveGPU       bool
	exclusiveAll       bool
	disableTensorSplit bool
	allowedGPUs        []int
	hostOverheadBytes  uint64
	waiters            []*waiter
	loadCtx            context.Context // canceled on Close, competing demand, or OrphanLoadGrace expiry
	cancel             context.CancelFunc
	orphanTimer        *time.Timer // armed while slotLoading has 0 waiters and no competing group
	resolved           bool        // outcome delivered or the group was abandoned
}

// impossibleGPUIndex is a non-negative sentinel GPU index that matches no
// physical device, used when entry-level and router-level AllowedGPUs filters
// have an empty intersection so placement reports ErrPlacementImpossible
// rather than silently dropping the filter.
const impossibleGPUIndex = math.MaxInt

// intersectAllowedGPUs combines an entry-level AllowedGPUs filter with the
// router-level AllowedGPUs filter.
func intersectAllowedGPUs(entryAllowed, cfgAllowed []int) []int {
	if len(entryAllowed) == 0 {
		return cfgAllowed
	}
	if len(cfgAllowed) == 0 {
		return entryAllowed
	}
	inCfg := make(map[int]bool, len(cfgAllowed))
	for _, idx := range cfgAllowed {
		inCfg[idx] = true
	}
	var out []int
	seen := make(map[int]bool, len(entryAllowed))
	for _, idx := range entryAllowed {
		if inCfg[idx] && !seen[idx] {
			seen[idx] = true
			out = append(out, idx)
		}
	}
	if len(out) == 0 {
		return []int{impossibleGPUIndex}
	}
	return out
}

// requiresExclusiveGPU reports whether the workload requires exclusive access
// to a full GPU (explicit CatalogEntry.ExclusiveGPU or discrete-GPU vLLM).
func (g *waitGroup) requiresExclusiveGPU() bool {
	return g.exclusiveGPU || (g.workload.Engine.Adapter == vllm.AdapterName && g.workload.Engine.Backend != "cpu" && g.workload.Engine.Backend != "metal")
}

// placementRequest builds the 3F placement request for the group's workload.
func (g *waitGroup) placementRequest(cfg Config) PlacementRequest {
	return PlacementRequest{
		ExclusiveGPU:       g.requiresExclusiveGPU(),
		DisableTensorSplit: g.disableTensorSplit,
		Backend:            g.workload.Engine.Backend,
		Estimate:           g.estimate,
		Policy:             cfg.PlacementPolicy,
		AllowedGPUs:        intersectAllowedGPUs(g.allowedGPUs, cfg.AllowedGPUs),
		HostOverheadBytes:  g.hostOverheadBytes,
		LayerCount:         g.workload.ModelSet.Metadata.LayerCount,
	}
}

// scheduler is the multi-model admission scheduler (workstream 3E,
// ARCHITECTURE.md §9 + §11 Phase 3): bounded queue, per-key single-flight
// coalescing, in-flight refcounting, fairness by oldest waiting group,
// min-residency drain-before-switch, per-slot reservation-backed admission
// with minimal LRU eviction, slot reservation through shutdown, crash
// monitoring and per-slot idle-TTL unloading.
type scheduler struct {
	changed chan<- struct{} // optional, coalesced worker updates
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

// statusFor reports the availability status of one catalog entry
// (ARCHITECTURE.md §9: missing, downloading, loading, ready, unloaded or
// failed) across multiple concurrent resident slots. It never exposes
// filesystem paths.
func (s *scheduler) statusFor(entry CatalogEntry) ModelStatus {
	if entry.Verifying {
		return StatusLoading
	}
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
		if slot.unreachable {
			return StatusFailed
		}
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
	// Collect every slot and its current handle under s.mu, and abort every
	// in-flight shared load: the runLoad cleanup path tears down any
	// materialized handle synchronously and releases the reservation.
	slots := make([]*residentSlot, 0, len(s.slots))
	handles := make([]adapters.ProcessHandle, 0, len(s.slots))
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
		if slot.handle != nil {
			handles = append(handles, slot.handle)
		}
		slots = append(slots, slot)
	}
	s.mu.Unlock()

	close(s.closeCh) // stop the idle monitor

	// Stop every resident handle concurrently (idempotent; the exit
	// watchers observe the exits via Wait()).
	var wg sync.WaitGroup
	for _, h := range handles {
		wg.Add(1)
		go func(handle adapters.ProcessHandle) {
			defer wg.Done()
			stopCtx, cancel := context.WithTimeout(ctx, s.cfg.ShutdownTimeout)
			defer cancel()
			_ = handle.Stop(stopCtx)
		}(h)
	}

	// Wait for every slot to be fully reaped (its exited channel closes
	// only after the process exited AND its reservation was released),
	// bounded by a single shared ShutdownTimeout timer across all slots.
	shutdownTimer := time.NewTimer(s.cfg.ShutdownTimeout)
	defer shutdownTimer.Stop()
	for _, slot := range slots {
		select {
		case <-slot.exited:
		case <-ctx.Done():
			return ctx.Err()
		case <-shutdownTimer.C:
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
