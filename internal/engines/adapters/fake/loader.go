package fake

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// Compile-time proof that the fake loader and handle satisfy the frozen
// contract interfaces.
var (
	_ adapters.WorkloadLoader = (*Loader)(nil)
	_ adapters.ProcessHandle  = (*FakeHandle)(nil)
)

// LoaderConfig configures the fake workload loader.
type LoaderConfig struct {
	// Server is the per-handle fake engine server configuration.
	Server ServerConfig
	// StartDelay simulates engine startup latency. Start honors context
	// cancellation while waiting.
	StartDelay time.Duration
	// StartErr, when set, makes every Start fail with this error
	// (wrapped), simulating spawn/readiness failure.
	StartErr error
	// CrashAfter, when > 0, injects a crash this long after Start
	// returns (state ready → crashed). Tests usually prefer the
	// deterministic FakeHandle.InjectCrash instead.
	CrashAfter time.Duration
}

// Loader is a fake adapters.WorkloadLoader: each Start spawns one
// FakeHandle backed by its own fake engine Server, ready for 1N router and
// 1L CLI tests.
type Loader struct {
	cfg LoaderConfig
	dir string // temp dir for per-instance logs

	mu      sync.Mutex
	handles []*FakeHandle
	nextID  int
	nextPID int
}

// NewLoader returns a fake loader with a private temp directory for
// instance logs. The caller must Close it when done.
func NewLoader(cfg LoaderConfig) (*Loader, error) {
	dir, err := os.MkdirTemp("", "llmmgr-fake-loader-*")
	if err != nil {
		return nil, fmt.Errorf("fake loader: create log dir: %w", err)
	}
	return &Loader{cfg: cfg, dir: dir, nextPID: 40000}, nil
}

// Start implements adapters.WorkloadLoader: it validates the workload,
// simulates the configured start delay/failure, then returns a live
// FakeHandle in StateReady. Context cancellation is honored while waiting.
func (l *Loader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	if err := w.Validate(); err != nil {
		return nil, fmt.Errorf("fake loader: invalid workload: %w", err)
	}
	if l.cfg.StartErr != nil {
		return nil, fmt.Errorf("fake loader: injected start failure: %w", l.cfg.StartErr)
	}
	if l.cfg.StartDelay > 0 {
		timer := time.NewTimer(l.cfg.StartDelay)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-timer.C:
		}
	}

	l.mu.Lock()
	l.nextID++
	l.nextPID++
	id := fmt.Sprintf("fake-%d", l.nextID)
	pid := l.nextPID
	l.mu.Unlock()

	server := NewServer(l.cfg.Server)
	h := &FakeHandle{
		id:       id,
		workload: w,
		key:      w.ResidencyKey(),
		server:   server,
		endpoint: server.URL(),
		pid:      pid,
		logPath:  filepath.Join(l.dir, id+".log"),
		wait:     make(chan adapters.ExitResult, 1),
		state:    adapters.StateStarting,
	}
	if err := h.appendLog("fake engine %s starting (pid %d, endpoint %s)", id, pid, h.endpoint); err != nil {
		server.Close()
		return nil, err
	}
	if err := h.transition(adapters.StateReady); err != nil {
		server.Close()
		return nil, err
	}
	if err := h.appendLog("fake engine %s ready at %s", id, h.endpoint); err != nil {
		_ = h.Stop(context.Background())
		return nil, err
	}
	if l.cfg.CrashAfter > 0 {
		time.AfterFunc(l.cfg.CrashAfter, h.InjectCrash)
	}

	l.mu.Lock()
	l.handles = append(l.handles, h)
	l.mu.Unlock()
	return h, nil
}

// Handles returns the handles started so far, in start order.
func (l *Loader) Handles() []*FakeHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]*FakeHandle, len(l.handles))
	copy(out, l.handles)
	return out
}

// Close gracefully stops every started handle, closes their servers and
// removes the loader temp directory. It is safe to call multiple times.
func (l *Loader) Close() error {
	l.mu.Lock()
	handles := l.handles
	l.handles = nil
	l.mu.Unlock()

	var firstErr error
	for _, h := range handles {
		if err := h.Stop(context.Background()); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if err := os.RemoveAll(l.dir); err != nil && firstErr == nil {
		firstErr = fmt.Errorf("fake loader: remove log dir: %w", err)
	}
	return firstErr
}

// FakeHandle is a fake adapters.ProcessHandle over one fake engine server.
// It supports graceful Stop, deterministic crash injection, an in-memory
// diagnostic ring plus a per-instance log file, and a Wait channel that
// receives exactly one ExitResult on exit.
type FakeHandle struct {
	id       string
	workload adapters.Workload
	key      string
	server   *Server
	endpoint string
	pid      int
	logPath  string
	wait     chan adapters.ExitResult

	mu     sync.Mutex
	state  adapters.InstanceState
	logBuf []byte // bounded diagnostic ring (last 64 KiB)
}

const logRingBytes = 64 << 10 // 64 KiB in-memory diagnostic ring

// ID implements adapters.ProcessHandle.
func (h *FakeHandle) ID() string { return h.id }

// Workload implements adapters.ProcessHandle.
func (h *FakeHandle) Workload() adapters.Workload { return h.workload }

// ResidencyKey implements adapters.ProcessHandle.
func (h *FakeHandle) ResidencyKey() string { return h.key }

// Endpoint implements adapters.ProcessHandle: the fake engine server URL,
// ready for direct HTTP proxying by the 1N router.
func (h *FakeHandle) Endpoint() string { return h.endpoint }

// PID implements adapters.ProcessHandle (a fake, monotonic PID).
func (h *FakeHandle) PID() int { return h.pid }

// State implements adapters.ProcessHandle.
func (h *FakeHandle) State() adapters.InstanceState {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.state
}

// Wait implements adapters.ProcessHandle: the channel receives exactly one
// ExitResult when the instance exits.
func (h *FakeHandle) Wait() <-chan adapters.ExitResult { return h.wait }

// LogPath implements adapters.ProcessHandle.
func (h *FakeHandle) LogPath() string { return h.logPath }

// LogTail implements adapters.ProcessHandle: the most recent maxBytes of
// the bounded in-memory diagnostic ring.
func (h *FakeHandle) LogTail(maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.logBuf) <= maxBytes {
		return string(h.logBuf)
	}
	return string(h.logBuf[len(h.logBuf)-maxBytes:])
}

// Server returns the backing fake engine server (test inspection only).
func (h *FakeHandle) Server() *Server { return h.server }

// Stop implements adapters.ProcessHandle: an intentional graceful shutdown
// (ready → stopping → stopped). It is idempotent on an exited instance and
// honors ctx cancellation while shutting down.
func (h *FakeHandle) Stop(ctx context.Context) error {
	h.mu.Lock()
	switch h.state {
	case adapters.StateStopped, adapters.StateCrashed:
		h.mu.Unlock()
		return nil // idempotent on an exited instance
	case adapters.StateStopping:
		h.mu.Unlock()
		return nil // another shutdown is already in progress
	}
	if err := ctx.Err(); err != nil {
		h.mu.Unlock()
		return err
	}
	if !adapters.ValidTransition(h.state, adapters.StateStopping) {
		h.mu.Unlock()
		return fmt.Errorf("fake handle %s: invalid transition %s → %s", h.id, h.state, adapters.StateStopping)
	}
	h.state = adapters.StateStopping
	h.mu.Unlock()

	if err := h.appendLog("fake engine %s stopping (intentional)", h.id); err != nil {
		return err
	}
	h.finish(adapters.ExitResult{
		ExitCode:    0,
		Signal:      "",
		Classified:  adapters.ClassifiedError{Class: adapters.ErrClassNone},
		ExitedAt:    time.Now(),
		Intentional: true,
	}, adapters.StateStopped)
	return h.appendLog("fake engine %s stopped", h.id)
}

// InjectCrash simulates an unexpected engine crash (ready|starting →
// crashed) and delivers the corresponding ExitResult. It is deterministic
// and idempotent: injecting into an exited instance is a no-op.
func (h *FakeHandle) InjectCrash() {
	h.mu.Lock()
	if h.state == adapters.StateStopped || h.state == adapters.StateCrashed {
		h.mu.Unlock()
		return
	}
	if !adapters.ValidTransition(h.state, adapters.StateCrashed) {
		h.mu.Unlock()
		return
	}
	h.state = adapters.StateCrashed
	h.mu.Unlock()

	_ = h.appendLog("fake engine %s crashed (injected)", h.id)
	h.finish(adapters.ExitResult{
		ExitCode: -1,
		Signal:   "SIGSEGV",
		Classified: adapters.ClassifiedError{
			Class:      adapters.ErrClassUnknown,
			Summary:    "injected crash",
			StderrTail: "fake engine: injected crash for testing",
		},
		ExitedAt:    time.Now(),
		Intentional: false,
	}, adapters.StateCrashed)
}

// finish records the terminal state, appends the log ring, closes the
// backing server and delivers exactly one ExitResult on the Wait channel.
func (h *FakeHandle) finish(result adapters.ExitResult, terminal adapters.InstanceState) {
	h.mu.Lock()
	h.state = terminal
	h.mu.Unlock()
	_ = h.appendLog("fake engine %s exited: code=%d signal=%q intentional=%v",
		h.id, result.ExitCode, result.Signal, result.Intentional)
	h.server.Close()
	h.wait <- result // buffered(1): exactly one delivery, never blocks
}

// transition moves the instance to a new state, enforcing the frozen
// transition graph.
func (h *FakeHandle) transition(to adapters.InstanceState) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if !adapters.ValidTransition(h.state, to) {
		return fmt.Errorf("fake handle %s: invalid transition %s → %s", h.id, h.state, to)
	}
	h.state = to
	return nil
}

// appendLog writes one line into the bounded diagnostic ring and the
// per-instance log file.
func (h *FakeHandle) appendLog(format string, args ...any) error {
	line := fmt.Sprintf(format, args...) + "\n"
	h.mu.Lock()
	h.logBuf = append(h.logBuf, line...)
	if overflow := len(h.logBuf) - logRingBytes; overflow > 0 {
		h.logBuf = h.logBuf[overflow:]
	}
	h.mu.Unlock()

	f, err := os.OpenFile(h.logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("fake handle %s: open log: %w", h.id, err)
	}
	if _, err := f.WriteString(line); err != nil {
		_ = f.Close()
		return fmt.Errorf("fake handle %s: write log: %w", h.id, err)
	}
	return f.Close()
}
