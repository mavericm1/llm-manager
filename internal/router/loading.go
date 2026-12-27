package router

import (
	"context"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// beginLoadLocked starts the single shared cold load for one group, creating
// its slot (and booking the ledger reservation up front when configured).
// The caller must hold s.mu.
func (s *scheduler) beginLoadLocked(g *waitGroup, wl adapters.Workload, res *Reservation) {
	g.resolved = false // remaining waiters may need another load after eviction
	g.loadCtx, g.cancel = context.WithCancel(context.Background())
	s.metrics.coldLoads.Add(1)
	slot := &residentSlot{
		key:          g.key,
		state:        slotLoading,
		workload:     wl,
		reservation:  res,
		group:        g,
		exclusiveAll: s.effectiveExclusiveAll(g),
		readyAt:      time.Now(),
		lastUsedAt:   time.Now(),
		exited:       make(chan struct{}),
	}
	s.slots[g.key] = slot
	s.notifyChange()
	go s.runLoad(slot, g)
}

// runLoad invokes the ONE loader.Start shared by all of the group's
// waiters and installs the resulting resident, or fails the group. Every
// exit path releases the ledger reservation before the waiters are woken.
func (s *scheduler) runLoad(slot *residentSlot, g *waitGroup) {
	started := time.Now()
	h, err := s.loader.Start(g.loadCtx, slot.workload)
	if err != nil {
		s.metrics.failedLoad.observe(time.Since(started))
		// Telemetry: every loader.Start failure or abort counts (the
		// waiters still receive the classified outcome below).
		s.metrics.loadFailures.Add(1)
	} else {
		s.metrics.coldLoad.observe(time.Since(started))
	}

	s.mu.Lock()

	if g.resolved {
		// All waiters left before the outcome arrived (disconnect or
		// timeout hygiene) or Close aborted the load: the load context was
		// canceled. Tear down any handle that still materialized
		// SYNCHRONOUSLY while keeping the slot (in slotStopping) and its
		// ledger reservation held — releasing s.mu across h.Stop so other
		// residents, /metrics and /v1/models stay responsive.
		if err == nil && h != nil {
			slot.state = slotStopping
			timeout := s.cfg.ShutdownTimeout
			s.mu.Unlock()
			stopCtx, cancel := context.WithTimeout(context.Background(), timeout)
			_ = h.Stop(stopCtx)
			cancel()
			s.mu.Lock()
		}
		s.detachSlotLocked(slot)
		s.pumpLocked()
		s.mu.Unlock()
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
		s.mu.Unlock()
		return
	}
	if s.closed {
		// Shutdown raced the load: do not install a new resident.
		slot.state = slotStopping
		timeout := s.cfg.ShutdownTimeout
		s.mu.Unlock()
		stopCtx, cancel := context.WithTimeout(context.Background(), timeout)
		_ = h.Stop(stopCtx)
		cancel()
		s.mu.Lock()
		s.detachSlotLocked(slot)
		s.pumpLocked()
		s.mu.Unlock()
		return
	}
	// Install the resident and admit waiters up to the parallel slot limit.
	// If the load finished during OrphanLoadGrace with zero waiters, start
	// its idle-TTL clock immediately so it stays warm for incoming retries
	// and unloads cleanly after IdleTTL if nobody arrives.
	slot.group = nil
	slot.handle = h
	slot.readyAt = time.Now()
	slot.lastUsedAt = slot.readyAt
	slot.idleSince = slot.readyAt
	slot.state = slotReady
	s.notifyChange()
	s.admitGroupLocked(slot, g)
	if slot.inFlight == 0 {
		select {
		case s.idleReset <- struct{}{}:
		default:
		}
	}
	go s.watchExit(slot)
	s.pumpLocked()
	s.mu.Unlock()
}

// admitGroupLocked leaves excess waiters in FIFO order for the next release.
// The caller must hold s.mu.
func (s *scheduler) admitGroupLocked(slot *residentSlot, g *waitGroup) {
	for len(g.waiters) > 0 {
		if !slot.hasCapacity() {
			return
		}
		w := g.waiters[0]
		g.waiters[0] = nil
		g.waiters = g.waiters[1:]
		if w.done {
			continue
		}
		w.done = true
		lease := s.leaseLocked(slot, w.directWorker, w.origin)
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

// isLoadingGroupLocked reports whether this group still owns a shared load.
func (s *scheduler) isLoadingGroupLocked(g *waitGroup) bool {
	slot := s.slots[g.key]
	return slot != nil && slot.state == slotLoading && slot.group == g && !g.resolved
}

// failNoAutoloadLocked fails any queued noAutoload waiters for key with
// errNotLoaded, clearing truncated slice pointers and removing empty groups.
// The caller must hold s.mu.
func (s *scheduler) failNoAutoloadLocked(key string) {
	g := s.groupByKey[key]
	if g == nil {
		return
	}
	remaining := g.waiters[:0]
	removed := false
	for _, w := range g.waiters {
		if w.done {
			removed = true
			continue
		}
		if w.noAutoload {
			w.done = true
			w.resultCh <- waiterResult{err: errNotLoaded} // buffered(1): never blocks
			removed = true
			continue
		}
		remaining = append(remaining, w)
	}
	clear(g.waiters[len(remaining):])
	g.waiters = remaining
	if removed {
		s.notifySlotChange(g.workload.Options.ParallelSlots)
	}
	if len(g.waiters) == 0 && !s.isLoadingGroupLocked(g) {
		s.removeGroupLocked(g)
	}
}

// dropWaiter removes one waiter and reports whether the model was ready
// when the wait ended. Other waiters keep their shared load.
// When the last waiter leaves a loading group:
//   - if a competing workload group is waiting for a slot OR OrphanLoadGrace
//     is disabled (< 0), the load is canceled immediately;
//   - otherwise the load keeps running for up to OrphanLoadGrace so a
//     retrying client can coalesce onto the already-loading (or newly ready)
//     engine instead of killing it mid-load and restarting from 0%.
func (s *scheduler) dropWaiter(w *waiter) (waitingForSlot bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	// A cold-start waiter may now be behind another request on a ready engine.
	waitingForSlot = s.slots[w.group.key].isReady()
	if w.done {
		return
	}
	w.done = true
	g := w.group
	for i, ww := range g.waiters {
		if ww == w {
			copy(g.waiters[i:], g.waiters[i+1:])
			g.waiters[len(g.waiters)-1] = nil
			g.waiters = g.waiters[:len(g.waiters)-1]
			s.notifySlotChange(g.workload.Options.ParallelSlots)
			break
		}
	}
	if len(g.waiters) == 0 {
		if s.isLoadingGroupLocked(g) {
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
	return waitingForSlot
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

// moveGroupToBackLocked moves key's wait group (if queued) to the back of
// the FIFO queue so competing workloads waiting for eviction load before it.
// The caller must hold s.mu.
func (s *scheduler) moveGroupToBackLocked(key string) {
	g := s.groupByKey[key]
	if g == nil {
		return
	}
	for i, gg := range s.groups {
		if gg == g {
			copy(s.groups[i:], s.groups[i+1:])
			s.groups[len(s.groups)-1] = g
			return
		}
	}
}

// removeGroupLocked detaches a group from the queue. The caller must hold
// s.mu.
func (s *scheduler) removeGroupLocked(g *waitGroup) {
	if s.groupByKey[g.key] == g {
		delete(s.groupByKey, g.key)
	}
	for i, gg := range s.groups {
		if gg == g {
			copy(s.groups[i:], s.groups[i+1:])
			s.groups[len(s.groups)-1] = nil
			s.groups = s.groups[:len(s.groups)-1]
			break
		}
	}
}
