package supervisor

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// Handle is the supervisor's adapters.ProcessHandle over one running engine
// instance. It is consumed by the CLI (1L: run/ps/logs) and the router (1N:
// proxy, residency, eviction): the workload, residency key and endpoint are
// fixed at spawn and never re-resolved.
type Handle struct {
	sup          *Supervisor
	instanceID   string
	workload     adapters.Workload
	key          string
	endpoint     string
	pid          int
	child        *ownedChild
	adapter      adapters.Adapter
	log          *LogWriter
	logPath      string
	grace        time.Duration
	watchWorkers bool

	// leaseID is the engineInventory lease this instance holds; empty
	// means no lease was recorded (nil store, or a child that exited
	// before its start identity could be read).
	leaseID string

	// wait receives exactly one ExitResult when the process exits
	// (buffered; consumers never block the supervisor).
	wait chan adapters.ExitResult
	// reapDone closes after the child was reaped AND the lease was
	// released AND the log file was closed — Stop waits on it.
	reapDone chan struct{}

	mu            sync.Mutex
	state         adapters.InstanceState
	stopRequested bool
}

// ID implements adapters.ProcessHandle: the unique instance identifier
// (also the engineInventory lease ID and the log file stem).
func (h *Handle) ID() string { return h.instanceID }

// Workload implements adapters.ProcessHandle.
func (h *Handle) Workload() adapters.Workload { return h.workload }

// ResidencyKey implements adapters.ProcessHandle (ARCHITECTURE.md §9).
func (h *Handle) ResidencyKey() string { return h.key }

// Endpoint implements adapters.ProcessHandle: the engine's local base URL
// ("http://127.0.0.1:<port>"), ready for direct HTTP proxying by the 1N
// router.
func (h *Handle) Endpoint() string { return h.endpoint }

// PID implements adapters.ProcessHandle.
func (h *Handle) PID() int { return h.pid }

// State implements adapters.ProcessHandle.
func (h *Handle) State() adapters.InstanceState {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.state
}

// Wait implements adapters.ProcessHandle: the channel receives exactly one
// ExitResult when the instance exits.
func (h *Handle) Wait() <-chan adapters.ExitResult { return h.wait }

// LogPath implements adapters.ProcessHandle: the per-instance log file
// under paths.LogsDir() (ARCHITECTURE.md §7 step 4).
func (h *Handle) LogPath() string { return h.logPath }

// LogTail implements adapters.ProcessHandle: the most recent maxBytes of
// the bounded in-memory diagnostic ring.
func (h *Handle) LogTail(maxBytes int) string { return h.log.Tail(maxBytes) }

// Stop initiates an intentional shutdown (starting|ready → stopping →
// stopped): SIGTERM to the process group, a bounded grace period, then
// SIGKILL survivors, then it waits until the child is reaped and the lease
// released. Stop is idempotent on an already-exited instance and honors ctx
// cancellation while the shutdown is in progress (the shutdown itself
// continues in the background).
func (h *Handle) Stop(ctx context.Context) error {
	h.mu.Lock()
	switch h.state {
	case adapters.StateStopped, adapters.StateCrashed:
		h.mu.Unlock()
		// Finalize transitions state before removing the lease and closing
		// logs; wait for reapDone so Stop/ShutdownAll only return once
		// teardown has finished (still idempotent when already closed).
		select {
		case <-h.reapDone:
			return nil
		default:
		}
		select {
		case <-h.reapDone:
			return nil
		case <-ctx.Done():
			return fmt.Errorf("supervisor: stop instance %q: finalizing exit: %w", h.instanceID, ctx.Err())
		}
	case adapters.StateStopping:
		h.mu.Unlock()
		// A shutdown is already in progress: wait for its completion.
		select {
		case <-h.reapDone:
			if h.watchWorkers && processGroupAlive(h.pid) {
				terminateProcessGroupUntilGone(h.pid, h.grace)
			}
			return nil
		case <-ctx.Done():
			return fmt.Errorf("supervisor: stop instance %q: shutdown in progress: %w", h.instanceID, ctx.Err())
		}
	default:
		// starting or ready: this call initiates the shutdown.
		h.stopRequested = true
		h.state = adapters.StateStopping
		h.mu.Unlock()
	}

	h.sup.emitEvent(adapters.StateEvent{
		InstanceID: h.instanceID,
		State:      adapters.StateStopping,
		At:         time.Now(),
		Message:    "shutdown requested: SIGTERM to process group",
	})

	// terminateProcessGroup waits on child.reaped (closed as soon as
	// cmd.Wait reaps h.pid) rather than reapDone so lease-cleanup or fsync
	// latency after reap can never trigger SIGKILL on a recycled PGID.
	reaped := h.reapDone
	if h.child != nil && h.child.reaped != nil {
		reaped = h.child.reaped
	}
	go func() {
		terminateProcessGroup(h.pid, h.grace, reaped)
	}()
	select {
	case <-h.reapDone:
		if h.watchWorkers && processGroupAlive(h.pid) {
			terminateProcessGroupUntilGone(h.pid, h.grace)
		}
		return nil
	case <-ctx.Done():
		return fmt.Errorf("supervisor: stop instance %q: shutdown in progress: %w", h.instanceID, ctx.Err())
	}
}

// finalize is the single post-ready exit handler: it consumes the one
// terminal outcome from the owner goroutine, applies the frozen state
// transition, releases the lease, closes the log file (all pipe output was
// drained before cmd.Wait returned), delivers exactly one ExitResult on the
// Wait channel and closes reapDone last (Stop waits for reap AND lease
// release).
func (h *Handle) finalize() {
	outcome := <-h.child.exited
	if h.watchWorkers && processGroupAlive(h.pid) {
		terminateProcessGroupUntilGone(h.pid, h.grace)
	}

	h.mu.Lock()
	intentional := h.stopRequested
	h.mu.Unlock()

	classified := classifyExit(h.adapter, h.log, intentional)
	result := buildExitResult(outcome, intentional, classified)

	if intentional {
		// stopping → stopped (the stopping transition already happened in
		// Stop; this is a defensive no-op otherwise).
		h.transition(adapters.StateStopping, "shutdown in progress")
		h.transition(adapters.StateStopped, exitSummary(result))
	} else {
		h.transition(adapters.StateCrashed, exitSummary(result))
	}

	if h.leaseID != "" {
		h.sup.removeLeaseDetached(h.leaseID)
	}
	_ = h.log.Close()
	h.sup.forget(h.instanceID)

	h.wait <- result // buffered(1): exactly one delivery, never blocks
	close(h.reapDone)
}

// transition moves the instance to a new state, enforcing the frozen
// transition graph (adapters.ValidTransition). Invalid transitions are
// refused without changing state.
func (h *Handle) transition(to adapters.InstanceState, message string) bool {
	h.mu.Lock()
	if !adapters.ValidTransition(h.state, to) {
		h.mu.Unlock()
		return false
	}
	h.state = to
	h.mu.Unlock()
	h.sup.emitEvent(adapters.StateEvent{
		InstanceID: h.instanceID,
		State:      to,
		At:         time.Now(),
		Message:    message,
	})
	return true
}

// exitSummary renders a one-line diagnostic summary of an exit outcome.
func exitSummary(r adapters.ExitResult) string {
	if r.Signal != "" {
		return fmt.Sprintf("engine exited: signal=%s code=%d intentional=%v", r.Signal, r.ExitCode, r.Intentional)
	}
	return fmt.Sprintf("engine exited: code=%d intentional=%v", r.ExitCode, r.Intentional)
}
