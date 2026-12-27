package router

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Acquire obtains one in-flight reference for the entry's workload
// (ARCHITECTURE.md §9 steps 3–4). Fast path: a ready resident slot matching
// the workload's ResidencyKey with spare capacity is admitted atomically.
// Otherwise the request joins (or creates) its key's FIFO wait group; N
// concurrent requests for the same key coalesce into ONE shared
// loader.Start. The call blocks until the engine is ready, the request
// context is canceled, or LoadTimeout expires.
func (s *scheduler) Acquire(ctx context.Context, entry CatalogEntry) (*Lease, error) {
	return s.acquire(ctx, entry, admissionOptions{})
}

var errNotLoaded = errors.New("model not loaded")

type admissionOptions struct {
	origin     string
	noAutoload bool
	forwarded  bool // authenticated internal route, never a client-supplied header
}

func (s *scheduler) acquire(ctx context.Context, entry CatalogEntry, opts admissionOptions) (*Lease, error) {
	key := entry.Workload.ResidencyKey()
	if !opts.forwarded || s.cfg.Cluster.MeshPeers == "" || len(opts.origin) > 64 {
		opts.origin = ""
	}
	directWorker := (s.cfg.Cluster.Join != "" || s.cfg.Cluster.MeshPeers != "") && !opts.forwarded

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, ErrRouterClosed
	}
	if len(s.groups) > 0 {
		s.pumpLocked()
	}
	slot := s.slots[key]
	ready := slot.isReady()
	if ready && slot.hasCapacity() {
		lease := s.leaseLocked(slot, directWorker, opts.origin)
		s.notifySlotChange(slot.workload.Options.ParallelSlots)
		s.mu.Unlock()
		return lease, nil
	}
	if opts.noAutoload && !ready {
		s.mu.Unlock()
		return nil, errNotLoaded
	}
	// Bounded queue: reject when queued waiters are at the depth limit.
	if s.queuedCountLocked() >= s.cfg.MaxQueueDepth {
		s.mu.Unlock()
		s.metrics.queueRejects.Add(1)
		return nil, ErrQueueFull
	}
	g := s.groupByKey[key]
	if g == nil {
		g = s.newGroup(entry, key)
		s.groupByKey[key] = g
		s.groups = append(s.groups, g)
	} else if g.orphanTimer != nil {
		// A retrying request rescued an in-flight orphaned load during its
		// grace window: disarm the timer so the load continues cleanly.
		g.orphanTimer.Stop()
		g.orphanTimer = nil
	}
	w := &waiter{group: g, noAutoload: opts.noAutoload, directWorker: directWorker, origin: opts.origin, resultCh: make(chan waiterResult, 1)}
	g.waiters = append(g.waiters, w)
	s.notifySlotChange(g.workload.Options.ParallelSlots)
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
		waitingForSlot := s.dropWaiter(w)
		select {
		case res := <-w.resultCh:
			if res.lease != nil {
				res.lease.Release()
			}
		default:
		}
		if waitingForSlot {
			return nil, ErrQueueTimeout
		}
		return nil, ErrLoadTimeout
	}
}

// leaseLocked accounts for both immediate and queued admissions under s.mu.
func (s *scheduler) leaseLocked(slot *residentSlot, directWorker bool, origin string) *Lease {
	slot.inFlight++
	if origin != "" {
		if slot.byOrigin == nil {
			slot.byOrigin = make(map[string]int)
		}
		slot.byOrigin[origin]++
	}
	if directWorker {
		slot.directInFlight++
	}
	slot.lastUsedAt = time.Now()
	slot.idleSince = time.Time{}
	return &Lease{workload: slot.workload, s: s, key: slot.key, handle: slot.handle, endpoint: slot.handle.Endpoint(), directWorker: directWorker, origin: origin}
}

func (s *scheduler) newGroup(entry CatalogEntry, key string) *waitGroup {
	// A GPU backend can first appear after verification or a hot reload.
	// Preserve existing ledger reservations and run that workload alone
	// when this ledger has no capacity measurement for its backend.
	exclusive := entry.ExclusiveAll
	if s.ledger != nil && s.cfg.PlacementPolicy != PolicyCPUOnly {
		switch DeviceKind(entry.Workload.Engine.Backend) {
		case DeviceKindCUDA, DeviceKindVulkan, DeviceKindSYCL, DeviceKindROCm:
			exclusive = exclusive || !s.ledgerTracksBackend(entry.Workload.Engine.Backend)
		}
	}
	return &waitGroup{
		key:                key,
		workload:           entry.Workload,
		estimate:           s.estimateFor(entry),
		exclusiveGPU:       entry.ExclusiveGPU,
		exclusiveAll:       exclusive,
		disableTensorSplit: entry.DisableTensorSplit,
		allowedGPUs:        append([]int(nil), entry.AllowedGPUs...),
		hostOverheadBytes:  entry.HostOverheadBytes,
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
// Each cycle first cleans up empty groups (aborting orphaned loading groups
// when competing waiters exist), then starts loads or triggers due
// evictions/drains for waiting groups without slots in FIFO order — oldest
// first — while capacity and the reservation-through-reap rule allow, and
// finally admits queued waiters onto remaining ready, non-draining slots
// with spare capacity. Evaluating non-resident demand first guarantees a
// competing workload past MinResidency gets priority even when a slot
// release or fresh request races ahead of the delayed repump timer, while
// preserving MaxLoaded > 1 coexistence whenever no eviction is required.
func (s *scheduler) pumpLocked() {
	if s.closed {
		return
	}
	// Drain progression first: a draining slot with no in-flight requests
	// is stopped now (never killing a live stream).
	s.progressDrainsLocked()
	for {
		progressed := false
		// 1. Clean up empty groups, aborting orphaned loading groups
		// immediately if a competing workload group now needs capacity.
		for _, g := range append([]*waitGroup(nil), s.groups...) {
			if len(g.waiters) > 0 {
				continue
			}
			if s.isLoadingGroupLocked(g) {
				if s.hasCompetingWaitersLocked(g.key) {
					s.abortLoadingGroupLocked(g)
					progressed = true
				}
				continue // keep orphaned loading group alive during OrphanLoadGrace
			}
			s.removeGroupLocked(g)
			progressed = true
		}
		// 2. Start loads (or trigger due evictions/drains) for waiting groups
		// without slots, oldest first. While ANY slot is mid-shutdown its
		// reservation (and the VRAM it backs) is held until the process is
		// fully reaped: no new load may start overlapping it (zero
		// double-booking). The reaps re-pump.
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
		if progressed {
			continue
		}
		// 3. Admit every group with a ready, non-draining slot and spare
		// capacity.
		for _, g := range append([]*waitGroup(nil), s.groups...) {
			if len(g.waiters) == 0 {
				continue
			}
			if slot := s.slots[g.key]; slot.isReady() && slot.hasCapacity() {
				s.admitGroupLocked(slot, g)
				progressed = true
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

// hasExclusiveSlotLocked reports whether any currently tracked slot (loading,
// ready, or stopping) requires exclusive access to the host. The caller must
// hold s.mu.
func (s *scheduler) hasExclusiveSlotLocked() bool {
	for _, slot := range s.slots {
		if slot.exclusiveAll {
			return true
		}
	}
	return false
}

// ledgerTracksBackend reports whether the configured resource ledger tracks
// capacity for the given engine backend. CPU and Metal always use host-ram
// (or discrete metal:* devices), while discrete GPU backends require at least
// one matching device kind in the ledger.
func (s *scheduler) ledgerTracksBackend(backend string) bool {
	if s.ledger == nil {
		return false
	}
	if backend == "cpu" || backend == "metal" {
		return true
	}
	return s.ledger.tracksKind(DeviceKind(backend))
}

// effectiveExclusiveAll reports whether g requires host-wide exclusivity.
// When no resource ledger is configured (e.g. an untracked managed backend
// disabled ledger tracking), per-GPU exclusivity cannot be enforced on an
// individual device, so ExclusiveGPU is conservatively promoted to
// ExclusiveAll.
func (s *scheduler) effectiveExclusiveAll(g *waitGroup) bool {
	return g.exclusiveAll || (s.ledger == nil && g.requiresExclusiveGPU())
}

// tryAdmitLocked attempts to admit one waiting group by starting its load:
// directly when a slot is free (and, with a ledger, when the placement
// reserves cleanly), otherwise through minimal LRU eviction, slot draining
// or — for a demonstrably impossible placement — an immediate actionable
// failure. It reports whether it changed state (started a load, began
// stopping victims, marked a drain or failed the group). The caller must
// hold s.mu.
func (s *scheduler) tryAdmitLocked(g *waitGroup) bool {
	exclusiveAll := s.effectiveExclusiveAll(g)
	if s.hasExclusiveSlotLocked() || (exclusiveAll && len(s.slots) > 0) {
		if s.ledger != nil && (!exclusiveAll || s.ledgerTracksBackend(g.workload.Engine.Backend)) {
			if _, err := PlanPlacementForCapacity(s.ledger, g.placementRequest(s.cfg)); err != nil {
				s.history[g.key] = StatusFailed
				s.failGroupLocked(g, fmt.Errorf("%w: %v", ErrPlacementImpossible, err))
				return true
			}
		}
		victims := s.idleVictimsLocked()
		if len(victims) > 0 {
			for _, v := range victims {
				s.beginStopLocked(v)
			}
			if len(victims) < len(s.slots) {
				s.makeRoomLocked()
			}
			return true
		}
		return s.makeRoomLocked()
	}
	if exclusiveAll {
		if s.ledger == nil || !s.ledgerTracksBackend(g.workload.Engine.Backend) {
			s.beginLoadLocked(g, g.workload, nil)
			return true
		}
		return s.tryAdmitLedgerLocked(g)
	}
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
	var unreserved []*residentSlot
	victimIDs := make([]string, 0, len(victims))
	for _, v := range victims {
		if v.reservation == nil {
			unreserved = append(unreserved, v)
			continue
		}
		victimIDs = append(victimIDs, v.reservation.ID)
	}
	prefix, ok := s.ledger.CanFitWithEviction(capPlan.Allocations, victimIDs)
	if !ok {
		if len(unreserved) > 0 {
			for _, v := range unreserved {
				s.beginStopLocked(v)
			}
			return true
		}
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
		if victims[0].reservation == nil {
			s.beginStopLocked(victims[0])
			return true
		}
		prefix = []string{victims[0].reservation.ID}
	}
	stopped := false
	for _, id := range prefix {
		if slot := s.slotByReservationID(id); slot.isReady() {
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
