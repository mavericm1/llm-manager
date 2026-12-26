package router

import (
	"context"
	"sort"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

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
		if !slot.isReady() || slot.inFlight > 0 {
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
		if !slot.isReady() {
			continue
		}
		if s.minResidencyElapsedLocked(slot) {
			slot.draining = true
			s.failNoAutoloadLocked(slot.key)
			// Give the competing workload the next load, even if this
			// resident already had requests waiting for parallel slots.
			s.moveGroupToBackLocked(slot.key)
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
	if marked {
		s.notifyChange()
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

// beginStopLocked initiates an intentional shutdown of one slot while
// KEEPING its residency slot and ledger reservation held: loader.Start for
// the next workload only runs after the old process has completely exited
// and its reservation released (no overlapping VRAM allocations). The exit
// watcher frees the slot. The caller must hold s.mu.
func (s *scheduler) beginStopLocked(slot *residentSlot) {
	s.failNoAutoloadLocked(slot.key)
	if !slot.draining {
		// Give competing workloads priority over queued same-model waiters
		// when evicting an idle resident so it does not reload first.
		s.moveGroupToBackLocked(slot.key)
	}
	slot.state = slotStopping
	s.notifyChange()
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
		if result.Intentional && !slot.unreachable {
			s.history[slot.key] = StatusUnloaded
		} else {
			s.history[slot.key] = StatusFailed
		}
		// Release ONLY after the process reaped: the reservation held the
		// VRAM budget through shutdown.
		s.releaseReservationLocked(slot)
		delete(s.slots, slot.key)
		s.failNoAutoloadLocked(slot.key)
		s.notifyChange()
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
		s.notifyChange()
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
func (s *scheduler) releaseInFlight(key string, h adapters.ProcessHandle, directWorker bool, origin string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot, ok := s.slots[key]; ok && slot.state == slotReady && slot.handle == h {
		if slot.inFlight > 0 {
			slot.inFlight--
			if origin != "" {
				slot.byOrigin[origin]--
				if slot.byOrigin[origin] == 0 {
					delete(slot.byOrigin, origin)
				}
			}
			if directWorker {
				slot.directInFlight--
			}
			s.notifySlotChange(slot.workload.Options.ParallelSlots)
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

// idleMonitor schedules exact per-slot idle-TTL expirations: it wakes only
// when an idle slot becomes due or when idleReset signals a newly idle slot,
// avoiding both periodic wakeups when idle and up to 2× IdleTTL ticker lag.
func (s *scheduler) idleMonitor() {
	var timer *time.Timer
	var timerCh <-chan time.Time
	stopTimer := func() {
		if timer != nil {
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
			timer = nil
			timerCh = nil
		}
	}
	defer stopTimer()

	for {
		nextDelay, hasIdle := s.checkIdle()
		stopTimer()
		if hasIdle {
			if nextDelay <= 0 {
				nextDelay = time.Millisecond
			}
			timer = time.NewTimer(nextDelay)
			timerCh = timer.C
		}
		select {
		case <-s.closeCh:
			return
		case <-s.idleReset:
		case <-timerCh:
		}
	}
}

// checkIdle performs one per-slot idle-unload evaluation: every idle slot
// independently unloads after IdleTTL without touching other active
// resident slots. It returns the shortest remaining wait until the next idle
// slot expires (and whether any idle slot is pending).
func (s *scheduler) checkIdle() (time.Duration, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return 0, false
	}
	var minRemaining time.Duration
	hasIdle := false
	for _, slot := range s.slots {
		if !slot.isReady() || slot.inFlight > 0 {
			continue
		}
		if _, waiting := s.groupByKey[slot.key]; waiting {
			continue
		}
		if slot.idleSince.IsZero() {
			continue
		}
		elapsed := time.Since(slot.idleSince)
		if elapsed >= s.cfg.IdleTTL {
			s.beginStopLocked(slot)
			continue
		}
		remaining := s.cfg.IdleTTL - elapsed
		if !hasIdle || remaining < minRemaining {
			minRemaining = remaining
			hasIdle = true
		}
	}
	return minRemaining, hasIdle
}
