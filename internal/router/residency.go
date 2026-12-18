package router

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// Residency defaults (ARCHITECTURE.md §9: "Default max-loaded=1 in v1",
// "unload idle engines after a configurable TTL (default 5 minutes)").
const (
	// DefaultMaxLoaded is the number of resident workloads (v1: exactly 1).
	DefaultMaxLoaded = 1
	// DefaultMaxQueueDepth bounds the number of queued waiters.
	DefaultMaxQueueDepth = 32
	// DefaultLoadTimeout bounds how long a waiter waits for cold-load
	// readiness before a 504.
	DefaultLoadTimeout = 60 * time.Second
	// DefaultMinResidency amortizes engine starts: the resident is not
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

// Config configures the router and its single-resident scheduler. Zero (or
// negative) values fall back to the documented defaults.
type Config struct {
	// MaxLoaded is the number of resident workloads. v1 supports exactly
	// one (ARCHITECTURE.md §9: "Default max-loaded=1 in v1").
	MaxLoaded int
	// MaxQueueDepth bounds queued waiters; exceeding it rejects with 429.
	MaxQueueDepth int
	// LoadTimeout bounds cold-load waiting per request (504 on expiry).
	LoadTimeout time.Duration
	// MinResidency is the minimum time a resident stays before a switch
	// to another waiting workload group.
	MinResidency time.Duration
	// IdleTTL stops an idle resident engine after this duration.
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
}

// withDefaults validates and applies the documented defaults.
func (c Config) withDefaults() (Config, error) {
	if c.MaxLoaded == 0 {
		c.MaxLoaded = DefaultMaxLoaded
	}
	if c.MaxLoaded != 1 {
		return c, fmt.Errorf("router: MaxLoaded %d is not supported: v1 serves exactly one resident workload", c.MaxLoaded)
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
	return c, nil
}

// Lease is one in-flight reference to the resident engine (ARCHITECTURE.md
// §9 step 4: "Acquire an in-flight reference atomically with the ready-state
// check"). The caller MUST Release the lease exactly when the proxied
// response — including the full lifetime of an SSE stream — completes,
// errors or the client disconnects. The scheduler never evicts or stops a
// resident while its in-flight count is above zero.
type Lease struct {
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

// slotKind is the residency slot phase.
type slotKind int

const (
	slotFree     slotKind = iota // no engine, no load in flight
	slotLoading                  // one loader.Start in flight for a group
	slotLoaded                   // a ready resident engine
	slotStopping                 // intentional shutdown; the slot stays reserved until the process fully exits
)

// resident is the currently loaded engine instance.
type resident struct {
	key      string
	handle   adapters.ProcessHandle
	readyAt  time.Time
	inFlight int
	draining bool
	// exited is closed by the exit watcher once the process exit was
	// observed; Close waits on it.
	exited chan struct{}
}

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
	order    int64 // FIFO order of the group's first waiter
	waiters  []*waiter
	loadCtx  context.Context // canceled only when ALL waiters have left
	cancel   context.CancelFunc
	resolved bool // outcome delivered or the group was abandoned
}

// scheduler is the single-resident admission scheduler: bounded queue,
// single-flight coalescing, in-flight refcounting, fairness by oldest
// waiting group, min-residency drain-before-switch, slot reservation
// through shutdown, crash monitoring and idle-TTL unloading.
type scheduler struct {
	cfg    Config
	loader adapters.WorkloadLoader

	mu         sync.Mutex
	closed     bool
	slotKind   slotKind
	loadGroup  *waitGroup // slotLoading
	residentR  *resident  // slotLoaded | slotStopping
	groups     []*waitGroup
	groupByKey map[string]*waitGroup
	stopping   []*resident // residents with an initiated shutdown, not yet exited
	seq        int64
	history    map[string]ModelStatus // last terminal status per key (failed/unloaded)
	busy       bool
	idleSince  time.Time
	repump     *time.Timer // delayed re-evaluation while MinResidency elapses
	closeCh    chan struct{}
	idleReset  chan struct{}
}

// newScheduler validates the config, applies defaults and starts the idle
// monitor. Callers must Close it.
func newScheduler(cfg Config, loader adapters.WorkloadLoader) (*scheduler, error) {
	if loader == nil {
		return nil, errors.New("router: a workload loader is required")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, err
	}
	s := &scheduler{
		cfg:        cfg,
		loader:     loader,
		groupByKey: map[string]*waitGroup{},
		history:    map[string]ModelStatus{},
		closeCh:    make(chan struct{}),
		idleReset:  make(chan struct{}, 1),
	}
	go s.idleMonitor()
	return s, nil
}

// Acquire obtains one in-flight reference for the entry's workload
// (ARCHITECTURE.md §9 steps 3–4). Fast path: a ready resident matching the
// workload's ResidencyKey that is not draining is admitted atomically.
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
	// Fast path: resident matches, ready, not draining → atomic inFlight++.
	if s.slotKind == slotLoaded && s.residentR != nil {
		r := s.residentR
		if r.key == key && !r.draining {
			r.inFlight++
			s.markBusyLocked()
			lease := &Lease{s: s, key: key, handle: r.handle, endpoint: r.handle.Endpoint()}
			s.mu.Unlock()
			return lease, nil
		}
	}
	// Bounded queue: reject when queued waiters are at the depth limit.
	if s.queuedCountLocked() >= s.cfg.MaxQueueDepth {
		s.mu.Unlock()
		return nil, ErrQueueFull
	}
	g := s.groupByKey[key]
	if g == nil {
		g = &waitGroup{key: key, workload: entry.Workload, order: s.seq}
		s.seq++
		s.groupByKey[key] = g
		s.groups = append(s.groups, g)
	}
	w := &waiter{group: g, resultCh: make(chan waiterResult, 1)}
	g.waiters = append(g.waiters, w)
	s.markBusyLocked()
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
func (s *scheduler) pumpLocked() {
	if s.closed {
		return
	}
	for {
		switch s.slotKind {
		case slotFree:
			if len(s.groups) == 0 {
				return
			}
			g := s.groups[0]
			if len(g.waiters) == 0 {
				s.removeGroupLocked(g)
				continue
			}
			s.beginLoadLocked(g)
			return
		case slotLoading:
			// The shared loader.Start is in flight; its waiters are held
			// until ready, failure or cancellation. Nothing else to do.
			return
		case slotLoaded:
			r := s.residentR
			// Fairness + min residency: when another group is waiting and
			// MinResidency elapsed, stop admitting fresh requests for the
			// current workload (drain) and switch once in-flight hits 0.
			// While MinResidency is still elapsing, arm a delayed
			// re-evaluation so a switch is never missed when the last
			// in-flight request released early.
			if len(s.groups) > 0 && s.groups[0].key != r.key && !r.draining {
				if remaining := s.cfg.MinResidency - time.Since(r.readyAt); remaining > 0 {
					s.armRepumpLocked(remaining)
				} else {
					r.draining = true
				}
			}
			if r.draining {
				if r.inFlight == 0 {
					s.beginStopLocked(r)
				}
				return
			}
			// Serve the oldest waiting group when it matches the resident.
			if len(s.groups) > 0 && s.groups[0].key == r.key {
				s.admitGroupLocked(r, s.groups[0])
				continue
			}
			return
		case slotStopping:
			// The exit watcher frees the slot once the process fully
			// exited (slot reserved through shutdown — no overlapping
			// engine allocations).
			return
		}
	}
}

// armRepumpLocked schedules one delayed pumpLocked re-evaluation after d
// (used while MinResidency elapses with another group waiting). Stale
// timers are harmless: each firing only re-runs the idempotent state
// machine. The caller must hold s.mu.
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

// beginLoadLocked starts the single shared cold load for one group.
// The caller must hold s.mu.
func (s *scheduler) beginLoadLocked(g *waitGroup) {
	g.loadCtx, g.cancel = context.WithCancel(context.Background())
	s.slotKind = slotLoading
	s.loadGroup = g
	go s.runLoad(g)
}

// runLoad invokes the ONE loader.Start shared by all of the group's
// waiters and installs the resulting resident, or fails the group.
func (s *scheduler) runLoad(g *waitGroup) {
	h, err := s.loader.Start(g.loadCtx, g.workload)

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.slotKind == slotLoading && s.loadGroup == g {
		s.slotKind = slotFree
		s.loadGroup = nil
	}
	if g.resolved {
		// All waiters left before the outcome arrived (disconnect or
		// timeout hygiene): the load context was canceled. Tear down any
		// handle that still materialized SYNCHRONOUSLY so the slot is
		// fully reserved through shutdown — the next workload never
		// overlaps a dying process.
		if err == nil && h != nil {
			_ = h.Stop(context.Background())
		}
		s.pumpLocked()
		return
	}
	g.resolved = true
	if g.cancel != nil {
		g.cancel() // release the load context resources
	}
	if err != nil {
		s.history[g.key] = StatusFailed
		s.failGroupLocked(g, err)
		s.pumpLocked()
		return
	}
	if s.closed {
		// Shutdown raced the load: do not install a new resident.
		_ = h.Stop(context.Background())
		s.pumpLocked()
		return
	}
	r := &resident{
		key:     g.key,
		handle:  h,
		readyAt: time.Now(),
		exited:  make(chan struct{}),
	}
	s.slotKind = slotLoaded
	s.residentR = r
	// Admit every waiter of the group with one shared startup outcome.
	s.admitGroupLocked(r, g)
	go s.watchExit(r)
	s.pumpLocked()
}

// admitGroupLocked hands one in-flight lease to every pending waiter of the
// group and removes the group. The caller must hold s.mu.
func (s *scheduler) admitGroupLocked(r *resident, g *waitGroup) {
	for _, w := range g.waiters {
		if w.done {
			continue
		}
		w.done = true
		r.inFlight++
		lease := &Lease{s: s, key: r.key, handle: r.handle, endpoint: r.handle.Endpoint()}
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
// that waiter: a shared load stays alive while other waiters still need it,
// and the load context is canceled only when ALL waiters have left.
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
		if s.slotKind == slotLoading && s.loadGroup == g {
			// Last waiter gone: cancel the shared load cleanly and detach
			// the abandoned group so a fresh request starts a new load.
			g.resolved = true
			if g.cancel != nil {
				g.cancel()
			}
		}
		s.removeGroupLocked(g)
	} else {
		s.markBusyLocked()
	}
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
	s.markBusyLocked()
}

// beginStopLocked initiates an intentional shutdown of the resident while
// KEEPING the residency slot reserved: loader.Start for the next workload
// only runs after the old process has completely exited (no overlapping
// VRAM allocations). The exit watcher frees the slot. The caller must hold
// s.mu.
func (s *scheduler) beginStopLocked(r *resident) {
	s.slotKind = slotStopping
	s.stopping = append(s.stopping, r)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), s.cfg.ShutdownTimeout)
		defer cancel()
		_ = r.handle.Stop(ctx) // the exit watcher observes the exit via Wait()
	}()
}

// watchExit monitors one resident's process exit (ARCHITECTURE.md §9: crash
// monitoring). An unexpected crash clears the resident slot and records
// failed status; an intentional shutdown records unloaded and releases the
// reserved slot so the next waiting group can load.
func (s *scheduler) watchExit(r *resident) {
	result := <-r.handle.Wait()
	s.mu.Lock()
	for i, rr := range s.stopping {
		if rr == r {
			s.stopping = append(s.stopping[:i], s.stopping[i+1:]...)
			break
		}
	}
	if s.slotKind == slotLoaded || s.slotKind == slotStopping {
		if s.residentR == r {
			if result.Intentional {
				s.history[r.key] = StatusUnloaded
			} else {
				s.history[r.key] = StatusFailed
			}
			s.slotKind = slotFree
			s.residentR = nil
			s.pumpLocked()
		}
	}
	s.mu.Unlock()
	close(r.exited)
}

// releaseInFlight drops one in-flight reference when the full response (or
// SSE stream) completes, errors or the client disconnects, and re-runs the
// admission state machine (a drained resident may switch now).
func (s *scheduler) releaseInFlight(key string, h adapters.ProcessHandle) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.slotKind == slotLoaded && s.residentR != nil &&
		s.residentR.key == key && s.residentR.handle == h {
		r := s.residentR
		if r.inFlight > 0 {
			r.inFlight--
		}
		s.markBusyLocked()
		s.pumpLocked()
	}
}

// markBusyLocked refreshes the idle window bookkeeping. The caller must
// hold s.mu.
func (s *scheduler) markBusyLocked() {
	busy := len(s.groups) > 0 ||
		(s.slotKind == slotLoaded && s.residentR != nil && s.residentR.inFlight > 0)
	if busy {
		s.busy = true
		return
	}
	if !s.busy {
		return // still idle; keep the existing idle window
	}
	s.busy = false
	s.idleSince = time.Now()
	select {
	case s.idleReset <- struct{}{}:
	default:
	}
}

// idleMonitor stops an idle resident (in-flight == 0, no waiters) after
// IdleTTL and stops when the scheduler closes.
func (s *scheduler) idleMonitor() {
	timer := time.NewTimer(s.cfg.IdleTTL)
	defer timer.Stop()
	for {
		select {
		case <-s.closeCh:
			return
		case <-s.idleReset:
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
			timer.Reset(s.cfg.IdleTTL)
		case <-timer.C:
			s.checkIdle()
			timer.Reset(s.cfg.IdleTTL)
		}
	}
}

// checkIdle performs one idle-unload evaluation.
func (s *scheduler) checkIdle() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.busy {
		return
	}
	if s.slotKind != slotLoaded || s.residentR == nil {
		return
	}
	r := s.residentR
	if r.inFlight > 0 || r.draining || len(s.groups) > 0 {
		return
	}
	if time.Since(s.idleSince) < s.cfg.IdleTTL {
		return
	}
	s.beginStopLocked(r)
}

// statusFor reports the availability status of one catalog entry
// (ARCHITECTURE.md §9: missing, downloading, loading, ready, unloaded or
// failed). It never exposes filesystem paths.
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
	switch s.slotKind {
	case slotLoading:
		if s.loadGroup != nil && s.loadGroup.key == key {
			return StatusLoading
		}
	case slotLoaded:
		if s.residentR != nil && s.residentR.key == key {
			return StatusReady
		}
	case slotStopping:
		if s.residentR != nil && s.residentR.key == key {
			return StatusUnloaded
		}
	}
	if st, ok := s.history[key]; ok {
		return st
	}
	return StatusUnloaded
}

// Close gracefully stops any resident engine, rejects queued waiters and
// stops the background timers. It honors ctx cancellation and bounds the
// resident shutdown with ShutdownTimeout.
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
	// Collect every resident that must be reaped: the slot resident plus
	// any resident with an initiated shutdown that has not exited yet.
	var residents []*resident
	if s.slotKind == slotLoaded || s.slotKind == slotStopping {
		if s.residentR != nil {
			residents = append(residents, s.residentR)
		}
	}
	for _, r := range s.stopping {
		dup := false
		for _, have := range residents {
			if have == r {
				dup = true
				break
			}
		}
		if !dup {
			residents = append(residents, r)
		}
	}
	s.stopping = nil
	if s.slotKind == slotLoading && s.loadGroup != nil {
		s.loadGroup.resolved = true
		if s.loadGroup.cancel != nil {
			s.loadGroup.cancel()
		}
	}
	s.slotKind = slotFree
	s.loadGroup = nil
	s.residentR = nil
	s.mu.Unlock()

	close(s.closeCh) // stop the idle monitor

	for _, r := range residents {
		stopCtx, cancel := context.WithTimeout(ctx, s.cfg.ShutdownTimeout)
		_ = r.handle.Stop(stopCtx) // idempotent; the exit watcher observes
		cancel()
		select {
		case <-r.exited:
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(s.cfg.ShutdownTimeout):
			return fmt.Errorf("router: resident engine did not exit within %s", s.cfg.ShutdownTimeout)
		}
	}
	return nil
}
