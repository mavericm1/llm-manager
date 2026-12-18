package adapters

import (
	"context"
	"time"
)

// InstanceState is the lifecycle state of one supervised engine instance
// (ARCHITECTURE.md §7 supervisor contract).
type InstanceState string

const (
	// StatePulling means the model file set is still being acquired
	// (skipped for local sets, ARCHITECTURE.md §7 step 1).
	StatePulling InstanceState = "pulling"
	// StateStarting means the engine process is spawning or loading.
	StateStarting InstanceState = "starting"
	// StateReady means the engine serves requests.
	StateReady InstanceState = "ready"
	// StateStopping means an intentional shutdown is in progress.
	StateStopping InstanceState = "stopping"
	// StateStopped means the instance shut down intentionally.
	StateStopped InstanceState = "stopped"
	// StateCrashed means the process exited unexpectedly (startup or
	// runtime failure).
	StateCrashed InstanceState = "crashed"
)

// ValidTransition reports whether from → to is a legal instance state
// transition. The frozen transition graph (ARCHITECTURE.md §7 step 1):
//
//	pulling → starting
//	starting → ready | stopping | crashed
//	ready → stopping | crashed
//	stopping → stopped | crashed
//	stopped, crashed are terminal.
//
// Unexpected startup or runtime exit enters crashed; intentional shutdown
// goes through stopping → stopped.
func ValidTransition(from, to InstanceState) bool {
	switch from {
	case StatePulling:
		return to == StateStarting
	case StateStarting:
		return to == StateReady || to == StateStopping || to == StateCrashed
	case StateReady:
		return to == StateStopping || to == StateCrashed
	case StateStopping:
		return to == StateStopped || to == StateCrashed
	case StateStopped, StateCrashed:
		return false
	default:
		return false
	}
}

// StateEvent is one observed state change of a supervised instance, for
// logging, `ps` output and router availability metadata (ARCHITECTURE.md
// §9: missing, downloading, loading, ready, unloaded or failed).
type StateEvent struct {
	// InstanceID identifies the supervised instance.
	InstanceID string
	// State is the new state.
	State InstanceState
	// At is when the state was entered.
	At time.Time
	// Message is an optional human-readable detail.
	Message string
}

// ExitResult is the terminal outcome of one supervised engine process.
type ExitResult struct {
	// ExitCode is the process exit code (semantics implementation-
	// defined for signals; the supervisor reports what it observed).
	ExitCode int
	// Signal is the terminating signal name (e.g. "SIGTERM",
	// "SIGKILL"), empty for a normal exit.
	Signal string
	// Err is the process wait error, if any.
	Err error
	// Classified is the failure classification parsed from the bounded
	// stderr tail (ErrClassNone for intentional shutdowns).
	Classified ClassifiedError
	// ExitedAt is when the process exited.
	ExitedAt time.Time
	// Intentional reports whether the shutdown was intentional
	// (Stop/eviction) rather than a crash.
	Intentional bool
}

// ProcessHandle is the supervisor's (1M) handle over one running engine
// instance. It is consumed by the CLI (1L: run/ps/logs), the router (1N:
// proxy, residency, eviction) and never re-resolves anything: the workload,
// residency key and endpoint are fixed at spawn.
type ProcessHandle interface {
	// ID is the unique instance identifier.
	ID() string
	// Workload is the workload the instance runs.
	Workload() Workload
	// ResidencyKey is the workload's residency key (ARCHITECTURE.md §9).
	ResidencyKey() string
	// Endpoint is the engine's local base URL
	// (e.g. "http://127.0.0.1:<port>").
	Endpoint() string
	// PID is the engine process ID.
	PID() int
	// State is the current instance state.
	State() InstanceState
	// Wait returns a channel that receives exactly one ExitResult when
	// the process exits. The channel is buffered; consumers never block
	// the supervisor.
	Wait() <-chan ExitResult
	// LogPath is the per-instance log file path (ARCHITECTURE.md §7
	// step 4: stdout/stderr drained into per-instance logs).
	LogPath() string
	// LogTail returns up to maxBytes of the bounded in-memory diagnostic
	// ring (the most recent bytes), for `logs` and crash diagnostics.
	LogTail(maxBytes int) string
	// Stop initiates an intentional shutdown (stopping → stopped). It is
	// idempotent on an already-exited instance and honors ctx
	// cancellation while the shutdown is in progress.
	Stop(ctx context.Context) error
}

// WorkloadLoader is the seam through which the CLI (1L) and the router (1N)
// start and stop workloads. In production it is backed by the 1M
// supervisor; in tests by fake.Loader (1B). One Start call spawns (or
// reuses, for a coalescing loader) exactly one resident instance.
type WorkloadLoader interface {
	// Start resolves, spawns and waits for readiness of the workload,
	// honoring ctx cancellation, and returns the live process handle.
	Start(ctx context.Context, workload Workload) (ProcessHandle, error)
}
