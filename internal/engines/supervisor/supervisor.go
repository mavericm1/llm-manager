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
	// call when the engine reports an ephemeral-port bind race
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
// exit when one occurred (nil if a terminal probe led to a clean stop).
type StartError struct {
	// InstanceID is the supervised instance that failed.
	InstanceID string
	// Attempt is the 1-based spawn attempt that failed.
	Attempt int
	// Exit retains the observed wait status. A signal sent to clean up
	// after a failed probe is intentional and is not a cause of Err.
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
	cmd          *exec.Cmd
	pid          int
	watchWorkers bool
	started      chan error
	exited       chan exitOutcome
	reaped       chan struct{}
}

// exitOutcome is the terminal wait outcome of one child, normalized by the
// owner goroutine (platform-specific WaitStatus decoding stays in the
// spawn file).
type exitOutcome struct {
	err    error
	code   int    // process exit code; -1 when signalled or unknown
	signal string // terminating signal name ("" for a normal exit)
}

type shutdownSignals struct{ term, kill bool }

// A child may fail independently while a probe is being processed. Preserve
// its nonzero exit code or unrelated signal even if we also sent SIGTERM.
func (sent shutdownSignals) matches(outcome exitOutcome) bool {
	switch outcome.signal {
	case "SIGTERM":
		return sent.term
	case "SIGKILL":
		return sent.kill
	case "":
		return sent.term && outcome.err == nil && outcome.code == 0
	default:
		return false
	}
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
	// CheckLaunchModel revalidates files that may have changed since the
	// workload was resolved, including between port retries.
	CheckLaunchModel func(context.Context, adapters.Workload) error
	// CheckLaunchRevocations rechecks a resolved workload against current
	// trust state immediately before each spawn, including port retries.
	CheckLaunchRevocations func(context.Context, *store.Manager, adapters.EngineRef) error
	// StartupTimeout bounds readiness waiting and defaults to DefaultStartupTimeout.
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

// Option configures optional Supervisor behavior on NewSupervisor.
type Option func(*Supervisor)

// WithExplicitStartupTimeout marks d as an explicit operator-supplied startup
// timeout (such as a CLI or TUI flag) that takes precedence over per-adapter
// defaults.
func WithExplicitStartupTimeout(d time.Duration) Option {
	return func(s *Supervisor) {
		if d > 0 {
			s.startupTimeout = d
			s.explicitStartupTimeout = true
		}
	}
}

// startupTimeoutProvider is an optional interface adapters may implement to
// supply a per-workload startup deadline without modifying the frozen
// adapters.Adapter contract.
type startupTimeoutProvider interface {
	StartupTimeout(w adapters.Workload) time.Duration
}

// Supervisor spawns and supervises engine processes. It implements
// adapters.WorkloadLoader; `run` and `serve` share this implementation
// (ARCHITECTURE.md §7).
type Supervisor struct {
	paths                  config.Paths
	store                  *store.Manager
	registryMu             sync.RWMutex
	registry               *adapters.Registry
	digestAdapters         map[string]adapters.Adapter
	startupTimeout         time.Duration
	explicitStartupTimeout bool
	healthPollInterval     time.Duration
	shutdownGrace          time.Duration
	maxPortRetries         int
	checkLaunchModel       func(context.Context, adapters.Workload) error
	checkLaunchRevocations func(context.Context, *store.Manager, adapters.EngineRef) error
	onStateChange          func(adapters.StateEvent)

	mu              sync.Mutex
	handles         map[string]*Handle
	startingDigests map[string]int
	seq             int
}

// NewSupervisor validates cfg and applies the documented defaults and optional
// functional options.
func NewSupervisor(cfg Config, opts ...Option) (*Supervisor, error) {
	if cfg.Registry == nil {
		return nil, errors.New("supervisor: Config.Registry is required")
	}
	if cfg.Paths.StateHome() == "" || cfg.Paths.LogsDir() == "" {
		return nil, errors.New("supervisor: Config.Paths resolves an empty state/logs directory")
	}
	s := &Supervisor{
		paths:                  cfg.Paths,
		store:                  cfg.Store,
		registry:               cfg.Registry,
		digestAdapters:         map[string]adapters.Adapter{},
		startupTimeout:         cfg.StartupTimeout,
		healthPollInterval:     cfg.HealthPollInterval,
		shutdownGrace:          cfg.ShutdownGrace,
		maxPortRetries:         cfg.MaxPortRetries,
		checkLaunchModel:       cfg.CheckLaunchModel,
		checkLaunchRevocations: cfg.CheckLaunchRevocations,
		onStateChange:          cfg.OnStateChange,
		handles:                map[string]*Handle{},
		startingDigests:        map[string]int{},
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
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	return s, nil
}

// UpdateRegistry atomically replaces the adapter registry used for future
// Start calls (used during configuration reloads). Existing running processes
// and previously registered digest-pinned adapters remain unaffected.
func (s *Supervisor) UpdateRegistry(reg *adapters.Registry) {
	if reg == nil {
		return
	}
	s.registryMu.Lock()
	s.registry = reg
	s.registryMu.Unlock()
}

// RegisterDigestAdapter binds an immutable adapter instance to an exact
// engine identity digest so concurrent reloads never cross-wire old and new
// external engine configurations.
func (s *Supervisor) RegisterDigestAdapter(engineDigest string, adapter adapters.Adapter) {
	if engineDigest == "" || adapter == nil {
		return
	}
	s.registryMu.Lock()
	if s.digestAdapters == nil {
		s.digestAdapters = map[string]adapters.Adapter{}
	}
	s.digestAdapters[engineDigest] = adapter
	s.registryMu.Unlock()
}

// PruneDigestAdapters removes any digest-pinned adapter whose engine digest is
// neither present in keep nor referenced by any currently starting or live
// supervised instance.
func (s *Supervisor) PruneDigestAdapters(keep map[string]struct{}) {
	s.mu.Lock()
	active := make(map[string]struct{}, len(s.handles)+len(s.startingDigests))
	for _, h := range s.handles {
		if h != nil && h.workload.Engine.Digest != "" {
			active[h.workload.Engine.Digest] = struct{}{}
		}
	}
	for digest, count := range s.startingDigests {
		if count > 0 {
			active[digest] = struct{}{}
		}
	}
	s.registryMu.Lock()
	for digest := range s.digestAdapters {
		if _, ok := keep[digest]; ok {
			continue
		}
		if _, ok := active[digest]; ok {
			continue
		}
		delete(s.digestAdapters, digest)
	}
	s.registryMu.Unlock()
	s.mu.Unlock()
}

// EffectiveStartupTimeout returns the startup readiness deadline Start enforces
// for w. An explicit startup timeout configured via WithExplicitStartupTimeout
// takes precedence over adapter defaults; otherwise an adapter implementing
// startupTimeoutProvider overrides the supervisor fallback when positive.
func (s *Supervisor) EffectiveStartupTimeout(w adapters.Workload) time.Duration {
	if s.explicitStartupTimeout {
		return s.startupTimeout
	}
	if adapter, err := s.lookupAdapter(w); err == nil {
		return s.effectiveStartupTimeoutForAdapter(w, adapter)
	}
	return s.startupTimeout
}

func (s *Supervisor) effectiveStartupTimeoutForAdapter(w adapters.Workload, adapter adapters.Adapter) time.Duration {
	if s.explicitStartupTimeout {
		return s.startupTimeout
	}
	if provider, ok := adapter.(startupTimeoutProvider); ok {
		if d := provider.StartupTimeout(w); d > 0 {
			return d
		}
	}
	return s.startupTimeout
}

func (s *Supervisor) lookupAdapter(w adapters.Workload) (adapters.Adapter, error) {
	s.registryMu.RLock()
	if a, ok := s.digestAdapters[w.Engine.Digest]; ok && a.Name() == w.Engine.Adapter && a.Version() == w.Engine.AdapterVersion {
		s.registryMu.RUnlock()
		return a, nil
	}
	reg := s.registry
	s.registryMu.RUnlock()
	return reg.Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
}

// attemptOutcome is the verdict of one spawn attempt inside Start.
type attemptOutcome int

const (
	attemptReady attemptOutcome = iota
	attemptFail
)

// attemptResult carries one spawn attempt's verdict.
type attemptResult struct {
	handle     *Handle
	outcome    attemptOutcome
	stopped    bool // supervisor stopped the child during startup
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
	if w.Engine.Digest != "" {
		s.mu.Lock()
		if s.startingDigests == nil {
			s.startingDigests = map[string]int{}
		}
		s.startingDigests[w.Engine.Digest]++
		s.mu.Unlock()
		defer func() {
			s.mu.Lock()
			if s.startingDigests[w.Engine.Digest] <= 1 {
				delete(s.startingDigests, w.Engine.Digest)
			} else {
				s.startingDigests[w.Engine.Digest]--
			}
			s.mu.Unlock()
		}()
	}
	adapter, err := s.lookupAdapter(w)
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
		switch {
		case res.outcome == attemptReady:
			return res.handle, nil
		case res.classified.Class == adapters.ErrClassAddressInUse && res.classified.Retryable && attempt < s.maxPortRetries:
			// Either a terminal probe or child exit can win the race.
			// In both cases the child is reaped and its lease released.
			lw.Note("supervisor: attempt %d hit a retryable address-in-use bind race, retrying with a fresh ephemeral port", attempt)
			// Keep the complete log and combined tail. Only this next
			// child's stderr may determine its startup or runtime failure.
			lw.err.reset()
			continue
		default:
			_ = lw.Close()
			if res.classified.Class == adapters.ErrClassIncompatibleWeights {
				hint := adapters.ModelFileHint(w.Engine.Name, adapter.Capabilities(w.Engine).Formats)
				res.err = fmt.Errorf("%w. %s", res.err, hint)
			}
			state := adapters.StateCrashed
			if res.stopped {
				s.emitEvent(adapters.StateEvent{
					InstanceID: instanceID, State: adapters.StateStopping, At: time.Now(),
					Message: "stopping engine before readiness",
				})
				state = adapters.StateStopped
			}
			s.emitEvent(adapters.StateEvent{
				InstanceID: instanceID,
				State:      state,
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
	cmd := exec.Command(spec.Executable, spec.Args...)
	cmd.Env = spec.Env
	cmd.Dir = spec.WorkDir
	cmd.Stdout = lw.StdoutWriter()
	cmd.Stderr = lw.StderrWriter()

	watchWorkers := w.Engine.Linkage == store.LinkageManagedPython || w.Engine.Linkage == adapters.LinkageExternal
	if s.checkLaunchModel != nil {
		if err := s.checkLaunchModel(ctx, w); err != nil {
			lw.Note("supervisor: model verification failed: %v", err)
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: %w", instanceID, err)}
		}
	}
	if s.checkLaunchRevocations != nil {
		if err := s.checkLaunchRevocations(ctx, s.store, w.Engine); err != nil {
			lw.Note("supervisor: launch revocation check failed: %v", err)
			return attemptResult{outcome: attemptFail, err: fmt.Errorf("supervisor: instance %q: check launch revocations: %w", instanceID, err)}
		}
	}
	child := startChild(cmd, watchWorkers, s.shutdownGrace)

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
		return s.abortStart(child, "", fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err()))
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
			return s.abortStart(child, "", fmt.Errorf("supervisor: instance %q: read process start time for pid %d: %w",
				instanceID, pid, err))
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
				return s.abortStart(child, "", fmt.Errorf("supervisor: instance %q: record process lease: %w", instanceID, err))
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
		probeResults <- pollHealth(probeCtx, adapter, pid, port, s.healthPollInterval)
	}()
	startupTimeout := s.effectiveStartupTimeoutForAdapter(w, adapter)
	timer := time.NewTimer(startupTimeout)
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
						return s.abortStart(child, leaseID, fmt.Errorf("supervisor: instance %q: publish ready lease: %w", instanceID, err))
					}
				}
				h := s.newHandle(w, adapter, instanceID, lw, child, pid, endpoint, leaseRecorded)
				if !h.transition(adapters.StateReady, "engine is ready: "+endpoint) {
					// Unreachable under the frozen transition graph
					// (starting → ready); fail loudly rather than hand
					// out an inconsistent handle.
					s.forget(instanceID)
					return s.abortStart(child, leaseID, fmt.Errorf("supervisor: instance %q: invalid transition %s → %s",
						instanceID, h.State(), adapters.StateReady))
				}
				go h.finalize()
				return attemptResult{outcome: attemptReady, handle: h}
			case adapters.HealthFailed:
				if ctx.Err() != nil {
					return s.abortStart(child, leaseID, fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err()))
				}
				if errors.Is(res.Err, errListenerCheck) {
					lw.Note("supervisor: %v", res.Err)
				}
				outcome, stopped := s.abortLiveAttempt(child, leaseID)
				classified := classifyStartFailure(adapter, lw, port, res.Err)
				if classified.Class == adapters.ErrClassNone || (stopped && classified.Class == adapters.ErrClassUnknown) {
					classified.Class = adapters.ErrClassUnknown
					classified.Summary = "engine reported a terminal health failure before readiness"
				}
				if res.Message != "" {
					classified.Summary += "; last health probe: " + res.Message
				}
				failure := &StartError{
					InstanceID: instanceID,
					Attempt:    attempt,
					Classified: classified,
					StderrTail: classified.StderrTail,
					Err:        res.Err,
				}
				// A crashing engine can break the health connection before
				// Wait reports its status. Keep both observations even when
				// the probe wins the select.
				if outcome.err != nil {
					exitClass := classified
					if stopped {
						exitClass = adapters.ClassifiedError{Class: adapters.ErrClassNone}
					} else {
						failure.Err = errors.Join(res.Err, outcome.err)
					}
					exit := buildExitResult(outcome, stopped, exitClass)
					failure.Exit = &exit
				}
				return attemptResult{outcome: attemptFail, stopped: stopped, classified: classified, err: failure}
			}
		case outcome := <-child.exited:
			// The child exited before readiness (ARCHITECTURE.md §7 step
			// 4: return its exit status and classified stderr tail
			// immediately).
			classified := classifyStartFailure(adapter, lw, port, nil)
			exit := buildExitResult(outcome, false, classified)
			if leaseRecorded {
				s.removeLeaseDetached(instanceID)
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
			return s.abortStart(child, leaseID, fmt.Errorf("supervisor: instance %q: %w", instanceID, ctx.Err()))
		case <-timer.C:
			return s.abortStart(child, leaseID, fmt.Errorf("supervisor: instance %q: %w after %s",
				instanceID, ErrStartupTimeout, startupTimeout))
		}
	}
}

func (s *Supervisor) abortStart(child *ownedChild, leaseID string, err error) attemptResult {
	_, stopped := s.abortLiveAttempt(child, leaseID)
	return attemptResult{outcome: attemptFail, stopped: stopped, err: err}
}

// abortLiveAttempt terminates a still-live child during startup
// (cancellation, timeout or terminal health failure): SIGTERM to the process
// group → grace → SIGKILL, reap, then release the lease. The log writer is
// closed by the caller (Start closes it on every non-ready outcome).
// The bool reports whether the wait status matches our shutdown request.
func (s *Supervisor) abortLiveAttempt(child *ownedChild, leaseID string) (exitOutcome, bool) {
	var outcome exitOutcome
	var sent shutdownSignals
	if child != nil && child.pid > 0 {
		sent = terminateProcessGroup(child.pid, s.shutdownGrace, child.reaped)
		// The owner goroutine delivers the terminal outcome before closing
		// reaped, so this receive never blocks.
		outcome = <-child.exited
		if child.watchWorkers && processGroupAlive(child.pid) {
			terminateProcessGroupUntilGone(child.pid, s.shutdownGrace)
		}
	}
	if leaseID != "" {
		s.removeLeaseDetached(leaseID)
	}
	return outcome, sent.matches(outcome)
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
		sup:          s,
		instanceID:   instanceID,
		workload:     w,
		key:          w.ResidencyKey(),
		endpoint:     endpoint,
		pid:          pid,
		child:        child,
		adapter:      adapter,
		log:          lw,
		logPath:      lw.Path(),
		grace:        s.shutdownGrace,
		watchWorkers: child != nil && child.watchWorkers,
		wait:         make(chan adapters.ExitResult, 1),
		reapDone:     make(chan struct{}),
		state:        adapters.StateStarting,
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
