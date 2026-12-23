// Package supervisor implements the phase-1 process supervisor (workstream
// 1M, ARCHITECTURE.md §7 "Runtime adapters and supervision"): it spawns one
// resolved workload as an engine subprocess, reserves an ephemeral loopback
// port with bounded bind-race retry, races adapter health polling against a
// single process waiter and the startup deadline, drains stdout/stderr into
// per-instance logs and a bounded diagnostic ring, terminates process groups
// (SIGTERM → grace → SIGKILL) on shutdown, and persists engineInventory
// process leases (PID + process start identity) for the lifetime of each
// child.
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal packages (config paths, store leases, adapters
// lifecycle contract).
package supervisor

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Defaults (all overridable through Config).
const (
	// DefaultStartupTimeout bounds how long Start waits for readiness
	// (ARCHITECTURE.md §7 step 4: a fast crash still returns immediately,
	// while cold-loading large 20–70 GiB models with auto-fit and disk
	// reads routinely exceeds 60 seconds).
	DefaultStartupTimeout = 5 * time.Minute
	// DefaultHealthPollInterval is the gap between adapter health probes
	// while waiting for readiness.
	DefaultHealthPollInterval = 50 * time.Millisecond
	// DefaultShutdownGrace is the SIGTERM → SIGKILL grace period for one
	// process group (ARCHITECTURE.md §7 step 5).
	DefaultShutdownGrace = 5 * time.Second
	// DefaultMaxPortRetries bounds the total spawn attempts of one Start
	// call when an early child exit confirms an ephemeral-port bind race
	// (ARCHITECTURE.md §7 step 2: retry boundedly on a confirmed bind
	// race).
	DefaultMaxPortRetries = 5

	// spawnAckTimeout defensively bounds how long Start waits for the
	// owner goroutine's cmd.Start() verdict: fork/exec is bounded work, and
	// abandoning it could orphan a child that starts a moment later.
	spawnAckTimeout = 10 * time.Second
	// stderrTailBytes bounds the stderr tail handed to ParseError and kept
	// in StartError (the rings already bound it; this is the same bound).
	stderrTailBytes = DefaultRingBytes
	// cleanupTimeout bounds best-effort lease release during startup abort
	// and child finalization (file locks must never be held across engine
	// I/O, but store I/O itself stays bounded).
	cleanupTimeout = 10 * time.Second
	// maxInstanceBaseLen bounds the workload-derived prefix of an instance
	// ID (the log file name derives from it).
	maxInstanceBaseLen = 96
)

// ErrStartupTimeout marks a startup that exceeded Supervisor startup
// timeout while the child was still loading.
var ErrStartupTimeout = errors.New("startup timed out")

// Compile-time proof that the supervisor and handle implement the frozen
// lifecycle contract (docs/contracts/runtime-adapter.md §9).
var (
	_ adapters.WorkloadLoader = (*Supervisor)(nil)
	_ adapters.ProcessHandle  = (*Handle)(nil)
)

// StartError is returned by Start when a spawned child fails before
// readiness: it wraps the classified adapters.ClassifiedError (parsed from
// the bounded stderr tail) and the tail itself, plus the observed process
// exit when one occurred (nil for terminal health failures without exit).
type StartError struct {
	// InstanceID is the supervised instance that failed.
	InstanceID string
	// Attempt is the 1-based spawn attempt that failed.
	Attempt int
	// Exit is the observed exit outcome, when the child exited.
	Exit *adapters.ExitResult
	// Classified is the failure classification of the bounded stderr tail.
	Classified adapters.ClassifiedError
	// StderrTail is the bounded stderr tail the classification came from.
	StderrTail string
	// Err is the underlying wait or health error, if any.
	Err error
}

// Error implements error.
func (e *StartError) Error() string {
	return fmt.Sprintf("supervisor: instance %q failed during startup (attempt %d, class %q): %s",
		e.InstanceID, e.Attempt, e.Classified.Class, e.Classified.Summary)
}

// ErrorClass lets callers report the category without exposing worker logs.
func (e *StartError) ErrorClass() adapters.ErrorClass { return e.Classified.Class }

// Unwrap exposes the underlying wait/health error.
func (e *StartError) Unwrap() error { return e.Err }

// ownedChild is one spawned engine process plus its single owner goroutine
// (spawn_linux.go): started reports the cmd.Start() verdict, exited
// delivers exactly one terminal wait outcome, and reaped closes once the
// child is fully reaped by cmd.Wait().
type ownedChild struct {
	cmd     *exec.Cmd
	pid     int
	started chan error
	exited  chan exitOutcome
	reaped  chan struct{}
}

// exitOutcome is the terminal wait outcome of one child, normalized by the
// owner goroutine (platform-specific WaitStatus decoding stays in the
// spawn file).
type exitOutcome struct {
	err    error
	code   int    // process exit code; -1 when signalled or unknown
	signal string // terminating signal name ("" for a normal exit)
}

// Config configures a Supervisor. Zero (or negative) durations and counts
// fall back to the documented defaults; Store may be nil for pure in-memory
// operation (no engineInventory lease persistence).
type Config struct {
	// Paths is the XDG layout; LogsDir hosts the per-instance log files.
	Paths config.Paths
	// Store is the state store manager. When non-nil, process leases are
	// persisted in engineInventory.json (PID + process start identity) for
	// the lifetime of every child and removed on reap.
	Store *store.Manager
	// Registry resolves the workload's adapter by (name, version).
	Registry *adapters.Registry
	// StartupTimeout bounds readiness waiting (default 60s).
	StartupTimeout time.Duration
	// HealthPollInterval is the gap between health probes (default 50ms).
	HealthPollInterval time.Duration
	// ShutdownGrace is the SIGTERM → SIGKILL grace period (default 5s).
	ShutdownGrace time.Duration
	// MaxPortRetries bounds the total spawn attempts per Start on a
	// confirmed address-in-use bind race (default 5).
	MaxPortRetries int
	// OnStateChange observes every frozen state transition (logging, ps,
	// router availability metadata). It may be nil.
	OnStateChange func(adapters.StateEvent)
}

// Supervisor spawns and supervises engine processes. It implements
// adapters.WorkloadLoader; `run` and `serve` share this implementation
// (ARCHITECTURE.md §7).
type Supervisor struct {
	paths              config.Paths
	store              *store.Manager
	registry           *adapters.Registry
	startupTimeout     time.Duration
	healthPollInterval time.Duration
	shutdownGrace      time.Duration
	maxPortRetries     int
	onStateChange      func(adapters.StateEvent)

	mu      sync.Mutex
	handles map[string]*Handle
	seq     int
}

// NewSupervisor validates cfg and applies the documented defaults.
func NewSupervisor(cfg Config) (*Supervisor, error) {
	if cfg.Registry == nil {
		return nil, errors.New("supervisor: Config.Registry is required")
	}
	if cfg.Paths.StateHome() == "" || cfg.Paths.LogsDir() == "" {
		return nil, errors.New("supervisor: Config.Paths resolves an empty state/logs directory")
	}
	s := &Supervisor{
		paths:              cfg.Paths,
		store:              cfg.Store,
		registry:           cfg.Registry,
		startupTimeout:     cfg.StartupTimeout,
		healthPollInterval: cfg.HealthPollInterval,
		shutdownGrace:      cfg.ShutdownGrace,
		maxPortRetries:     cfg.MaxPortRetries,
		onStateChange:      cfg.OnStateChange,
		handles:            map[string]*Handle{},
	}
	if s.startupTimeout <= 0 {
		s.startupTimeout = DefaultStartupTimeout
	}
	if s.healthPollInterval <= 0 {
		s.healthPollInterval = DefaultHealthPollInterval
	}
	if s.shutdownGrace <= 0 {
		s.shutdownGrace = DefaultShutdownGrace
	}
	if s.maxPortRetries <= 0 {
		s.maxPortRetries = DefaultMaxPortRetries
	}
	return s, nil
}

// attemptOutcome is the verdict of one spawn attempt inside Start.
type attemptOutcome int

const (
	attemptReady attemptOutcome = iota
	attemptRetry
	attemptFail
)

// attemptResult carries one spawn attempt's verdict.
type attemptResult struct {
	handle     *Handle
	outcome    attemptOutcome
	err        error
	classified adapters.ClassifiedError
}

// Start implements adapters.WorkloadLoader: it validates the workload,
// resolves its adapter, reserves an ephemeral loopback port (retrying
// boundedly on a confirmed bind race), spawns the engine under Pdeathsig
// supervision, records the engineInventory process lease, and races adapter
// health polling against the startup deadline and the single process waiter.
// A fast child crash returns a *StartError with the classified stderr tail
// immediately — never waiting out the startup timeout. Context cancellation
// tears the child's process group down cleanly and removes the lease.
func (s *Supervisor) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	if err := w.Validate(); err != nil {
		return nil, fmt.Errorf("supervisor: invalid workload: %w", err)
	}
	adapter, err := s.registry.Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
	if err != nil {
		return nil, fmt.Errorf("supervisor: workload %q: %w", w.ID, err)
	}
	instanceID := s.nextInstanceID(w)
	lw, err := NewLogWriter(s.paths.LogsDir(), instanceID, 0)
	if err != nil {
		return nil, fmt.Errorf("supervisor: instance %q: %w", instanceID, err)
	}
	s.emitEvent(adapters.StateEvent{
		InstanceID: instanceID,
		State:      adapters.StateStarting,
		At:         time.Now(),
		Message:    "spawning engine process",
	})

	for attempt := 1; ; attempt++ {
		res := s.startAttempt(ctx, w, adapter, instanceID, lw, attempt)
		switch res.outcome {
		case attemptReady:
			return res.handle, nil
		case attemptRetry:
			// Confirmed ephemeral-port bind race (ARCHITECTURE.md §7 step
			// 2): retry with a fresh port, bounded by MaxPortRetries.
			lw.Note("supervisor: attempt %d hit a retryable address-in-use bind race (%s); retrying with a fresh ephemeral port",
				attempt, res.classified.Summary)
			continue
		default:
			_ = lw.Close()
			if res.classified.Class == adapters.ErrClassIncompatibleWeights {
				hint := adapters.ModelFileHint(w.Engine.Name, adapter.Capabilities(w.Engine).Formats)
				res.err = fmt.Errorf("%w. %s", res.err, hint)
			}
			s.emitEvent(adapters.StateEvent{
				InstanceID: instanceID,
				State:      adapters.StateCrashed,
				At:         time.Now(),
				Message:    res.err.Error(),
			})
			return nil, res.err
		}
	}
}

// startAttempt runs one spawn attempt: reserve port → BuildCmd → spawn
// under Pdeathsig → record lease → readiness race.
func (s *Supervisor) startAttempt(
	ctx context.Context,
	w adapters.Workload,
	adapter adapters.Adapter,
	instanceID string,
	lw *LogWriter,
	attempt int,
) attemptResult {
	if err := ctx.Err(); err != nil {
		return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, err)}
	}

	port, err := ReserveLoopbackPort()
	if err != nil {
		return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, err)}
	}
	endpoint := endpointURL(port)
	spec, err := adapter.BuildCmd(w, loopbackHost, port)
	if err != nil {
		return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: build command: %w", instanceID, err)}
	}

	// exec.Command with individual validated arguments — never a shell
	// (ARCHITECTURE.md §7 step 3); the adapter supplied the explicit
	// sanitized environment.
	var configDir string
	if len(spec.ConfigJSON) > 0 {
		configDir, err = os.MkdirTemp("", "llmmgr-engine-")
		if err != nil {
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: create engine config dir: %w", err)}
		}
		// Failed starts own their config until return. A ready handle
		// takes ownership until its child has been reaped.
		defer func() {
			if configDir != "" {
				_ = os.RemoveAll(configDir)
			}
		}()
		path := filepath.Join(configDir, "config.json")
		if err := os.WriteFile(path, spec.ConfigJSON, 0600); err != nil {
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: write engine config: %w", err)}
		}
		spec.Args = append(spec.Args, "--config", path)
	}
	cmd := exec.Command(spec.Executable, spec.Args...)
	cmd.Env = spec.Env
	cmd.Dir = spec.WorkDir
	cmd.Stdout = lw.StdoutWriter()
	cmd.Stderr = lw.StderrWriter()

	child := startChild(cmd)

	var startErr error
	select {
	case startErr = <-child.started:
	case <-ctx.Done():
		// Wait briefly for the spawn verdict: fork/exec is bounded work,
		// and abandoning it could orphan a child that starts a moment
		// later.
		select {
		case startErr = <-child.started:
		case <-time.After(spawnAckTimeout):
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: spawn of %q did not report within %s: %w",
				instanceID, spec.Executable, spawnAckTimeout, ctx.Err())}
		}
	}
	if startErr != nil {
		return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: spawn %q: %w",
			instanceID, spec.Executable, startErr)}
	}
	pid := child.pid

	if ctx.Err() != nil {
		s.abortLiveAttempt(child, "")
		return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err())}
	}

	// Lease persistence (docs/contracts/store-layout.md §3.5): record the
	// lease immediately after cmd.Start(), with PID + process start identity
	// so a recycled PID can never impersonate this engine.
	leaseRecorded := false
	if s.store != nil {
		startTime, err := store.ReadProcStartTime(pid)
		switch {
		case errors.Is(err, os.ErrNotExist):
			// The child already exited before its start identity could be
			// read; the readiness race below observes the exit.
		case err != nil:
			s.abortLiveAttempt(child, "")
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: read process start time for pid %d: %w",
				instanceID, pid, err)}
		default:
			lease := store.ProcessLease{
				LeaseID:        instanceID,
				WorkloadID:     w.ID,
				ModelSetDigest: w.ModelSet.SetDigest,
				EngineDigest:   w.Engine.Digest,
				PID:            pid,
				ProcStartTime:  startTime,
				Endpoint:       fmt.Sprintf("%s:%d", loopbackHost, port),
				State:          string(adapters.StateStarting),
				CreatedAt:      time.Now().UTC().Format(time.RFC3339),
			}
			if err := s.recordLease(ctx, lease, w.ModelSet.BaseDir); err != nil {
				s.abortLiveAttempt(child, "")
				return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: record process lease: %w", instanceID, err)}
			}
			leaseRecorded = true
		}
	}

	// Readiness race (ARCHITECTURE.md §7 step 4): race the health probe,
	// the startup deadline and the single process waiter against each
	// other. A fast child crash delivers its classified stderr tail
	// immediately instead of waiting out the startup timeout.
	probeResults := make(chan adapters.HealthResult, 1)
	probeCtx, cancelProbe := context.WithCancel(ctx)
	go func() {
		for {
			res := adapter.HealthCheck(probeCtx, endpoint)
			if res.State != adapters.HealthLoading {
				probeResults <- res
				return
			}
			select {
			case <-probeCtx.Done():
				return
			case <-time.After(s.healthPollInterval):
			}
		}
	}()
	timer := time.NewTimer(s.startupTimeout)
	defer timer.Stop()
	defer cancelProbe()

	leaseID := ""
	if leaseRecorded {
		leaseID = instanceID
	}

	for {
		select {
		case res := <-probeResults:
			switch res.State {
			case adapters.HealthReady:
				if leaseRecorded {
					updateCtx, cancel := s.cleanupDetached()
					err := s.setLeaseState(updateCtx, instanceID, string(adapters.StateReady))
					cancel()
					if err != nil {
						// The engine is ready but its lease cannot be
						// published: fail loudly and tear it down.
						s.abortLiveAttempt(child, leaseID)
						return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: publish ready lease: %w", instanceID, err)}
					}
				}
				h := s.newHandle(w, adapter, instanceID, lw, child, pid, endpoint, leaseRecorded)
				if !h.transition(adapters.StateReady, "engine is ready: "+endpoint) {
					// Unreachable under the frozen transition graph
					// (starting → ready); fail loudly rather than hand
					// out an inconsistent handle.
					s.forget(instanceID)
					s.abortLiveAttempt(child, leaseID)
					return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: invalid transition %s → %s",
						instanceID, h.State(), adapters.StateReady)}
				}
				h.configDir, configDir = configDir, ""
				go h.finalize()
				return attemptResult{outcome: attemptReady, handle: h}
			case adapters.HealthFailed:
				if ctx.Err() != nil {
					s.abortLiveAttempt(child, leaseID)
					return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err())}
				}
				s.abortLiveAttempt(child, leaseID)
				classified := classifyExit(adapter, lw, false)
				if classified.Class == adapters.ErrClassNone {
					classified.Class = adapters.ErrClassUnknown
					classified.Summary = "engine reported a terminal health failure before readiness"
				}
				if res.Message != "" {
					classified.Summary += "; last health probe: " + res.Message
				}
				return attemptResult{
					outcome:    attemptFail,
					classified: classified,
					err: &StartError{
						InstanceID: instanceID,
						Attempt:    attempt,
						Classified: classified,
						StderrTail: classified.StderrTail,
						Err:        res.Err,
					},
				}
			}
		case outcome := <-child.exited:
			// The child exited before readiness (ARCHITECTURE.md §7 step
			// 4: return its exit status and classified stderr tail
			// immediately).
			classified := classifyExit(adapter, lw, false)
			exit := buildExitResult(outcome, false, classified)
			if leaseRecorded {
				s.removeLeaseDetached(instanceID)
			}
			if classified.Retryable && attempt < s.maxPortRetries {
				return attemptResult{outcome: attemptRetry, classified: classified}
			}
			return attemptResult{
				outcome:    attemptFail,
				classified: classified,
				err: &StartError{
					InstanceID: instanceID,
					Attempt:    attempt,
					Exit:       &exit,
					Classified: classified,
					StderrTail: classified.StderrTail,
					Err:        outcome.err,
				},
			}
		case <-ctx.Done():
			// Startup cancellation: terminate the process group cleanly,
			// reap, release the lease.
			s.abortLiveAttempt(child, leaseID)
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err())}
		case <-timer.C:
			s.abortLiveAttempt(child, leaseID)
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w after %s",
				instanceID, ErrStartupTimeout, s.startupTimeout)}
		}
	}
}

// abortLiveAttempt terminates a still-live child during startup
// (cancellation, timeout or terminal health failure): SIGTERM to the process
// group → grace → SIGKILL, reap, then release the lease. The log writer is
// closed by the caller (Start closes it on every non-ready outcome).
func (s *Supervisor) abortLiveAttempt(child *ownedChild, leaseID string) {
	if child != nil && child.pid > 0 {
		terminateProcessGroup(child.pid, s.shutdownGrace, child.reaped)
		// The owner goroutine delivers the terminal outcome before closing
		// reaped, so this receive never blocks.
		<-child.exited
	}
	if leaseID != "" {
		s.removeLeaseDetached(leaseID)
	}
}

// cleanupDetached returns a bounded context for lease release during aborts
// and finalization: the caller's context may already be canceled, but the
// store update still must run (a stale lease is only reconciled later). The
// caller must invoke the returned cancel function.
func (s *Supervisor) cleanupDetached() (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.WithoutCancel(context.Background()), cleanupTimeout)
}

// removeLeaseDetached releases one lease on a detached bounded context.
func (s *Supervisor) removeLeaseDetached(leaseID string) {
	if leaseID == "" {
		return
	}
	ctx, cancel := s.cleanupDetached()
	defer cancel()
	s.removeLeaseQuiet(ctx, leaseID)
}

// newHandle builds the ProcessHandle for a ready instance and registers it
// with the supervisor (ShutdownAll and state tracking).
func (s *Supervisor) newHandle(
	w adapters.Workload,
	adapter adapters.Adapter,
	instanceID string,
	lw *LogWriter,
	child *ownedChild,
	pid int,
	endpoint string,
	leaseRecorded bool,
) *Handle {
	h := &Handle{
		sup:        s,
		instanceID: instanceID,
		workload:   w,
		key:        w.ResidencyKey(),
		endpoint:   endpoint,
		pid:        pid,
		child:      child,
		adapter:    adapter,
		log:        lw,
		logPath:    lw.Path(),
		grace:      s.shutdownGrace,
		wait:       make(chan adapters.ExitResult, 1),
		reapDone:   make(chan struct{}),
		state:      adapters.StateStarting,
	}
	if leaseRecorded {
		h.leaseID = instanceID
	}
	s.mu.Lock()
	s.handles[instanceID] = h
	s.mu.Unlock()
	return h
}

// ShutdownAll gracefully stops every active handle owned by this supervisor
// (used by the `run` signal handler and `serve` shutdown). It stops handles
// in instance-ID order and joins any errors; it honors ctx cancellation
// (a canceled ctx makes each Stop return early while the shutdown itself
// continues in the background).
func (s *Supervisor) ShutdownAll(ctx context.Context) error {
	s.mu.Lock()
	handles := make([]*Handle, 0, len(s.handles))
	for _, h := range s.handles {
		handles = append(handles, h)
	}
	s.mu.Unlock()
	sort.Slice(handles, func(i, j int) bool { return handles[i].instanceID < handles[j].instanceID })
	var errs []error
	for _, h := range handles {
		if err := h.Stop(ctx); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// emitEvent forwards one state change to the configured observer.
func (s *Supervisor) emitEvent(e adapters.StateEvent) {
	if s.onStateChange != nil {
		s.onStateChange(e)
	}
}

// forget removes a finalized handle from the supervisor's active set.
func (s *Supervisor) forget(instanceID string) {
	s.mu.Lock()
	delete(s.handles, instanceID)
	s.mu.Unlock()
}

// nextInstanceID mints a unique instance ID from the workload ID (sanitized
// into a safe path segment for the log file name) plus a monotonic suffix.
func (s *Supervisor) nextInstanceID(w adapters.Workload) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.seq++
	return fmt.Sprintf("%s-%d", sanitizeInstanceBase(w.ID), s.seq)
}

// sanitizeInstanceBase maps a workload ID into a safe path-segment prefix
// (config.ValidateSegment accepts only [A-Za-z0-9._-] and friends).
func sanitizeInstanceBase(id string) string {
	var b strings.Builder
	for _, r := range id {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '_', r == '-':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	out := b.String()
	if runes := []rune(out); len(runes) > maxInstanceBaseLen {
		out = string(runes[:maxInstanceBaseLen])
	}
	if out == "" {
		out = "instance"
	}
	return out
}

// buildExitResult normalizes one wait outcome into the frozen ExitResult.
func buildExitResult(outcome exitOutcome, intentional bool, classified adapters.ClassifiedError) adapters.ExitResult {
	return adapters.ExitResult{
		ExitCode:    outcome.code,
		Signal:      outcome.signal,
		Err:         outcome.err,
		Classified:  classified,
		ExitedAt:    time.Now(),
		Intentional: intentional,
	}
}

// classifyExit derives the frozen ClassifiedError for one exit: intentional
// shutdowns carry ErrClassNone; crashes are classified from the bounded
// stderr tail (ARCHITECTURE.md §7: ParseError(stderrTail)).
func classifyExit(adapter adapters.Adapter, lw *LogWriter, intentional bool) adapters.ClassifiedError {
	if intentional {
		return adapters.ClassifiedError{Class: adapters.ErrClassNone}
	}
	return adapter.ParseError(lw.StderrTail(stderrTailBytes))
}
