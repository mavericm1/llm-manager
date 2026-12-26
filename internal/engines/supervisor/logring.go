package supervisor

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/mavericm1/llm-manager/internal/config"
)

// DefaultRingBytes is the default capacity of the bounded diagnostic ring
// (64 KiB): the in-memory tail that survives a crash without buffering an
// unbounded amount of engine output (ARCHITECTURE.md §7 step 4).
const DefaultRingBytes = 64 << 10

// RingBuffer is a thread-safe bounded circular byte buffer. Writers never
// block: once the buffer is full, the oldest bytes are overwritten. It
// implements io.Writer so it can be attached to any drain path.
type RingBuffer struct {
	mu  sync.Mutex
	buf []byte
	w   int // next write index
	n   int // bytes currently held (<= cap)
}

// NewRingBuffer returns a ring buffer with the given capacity. A capacity
// <= 0 falls back to DefaultRingBytes.
func NewRingBuffer(capacity int) *RingBuffer {
	if capacity <= 0 {
		capacity = DefaultRingBytes
	}
	return &RingBuffer{buf: make([]byte, capacity)}
}

// Write implements io.Writer: it appends p, overwriting the oldest bytes
// when the buffer is full. It always consumes all of p and never fails.
func (r *RingBuffer) Write(p []byte) (int, error) {
	total := len(p)
	if total == 0 {
		return 0, nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if total >= len(r.buf) {
		copy(r.buf, p[total-len(r.buf):])
		r.w = 0
		r.n = len(r.buf)
		return total, nil
	}
	first := len(r.buf) - r.w
	if first > total {
		first = total
	}
	copy(r.buf[r.w:], p[:first])
	copy(r.buf, p[first:])
	r.w = (r.w + total) % len(r.buf)
	r.n += total
	if r.n > len(r.buf) {
		r.n = len(r.buf)
	}
	return total, nil
}

// Tail returns the most recent up to n bytes held, in order.
func (r *RingBuffer) Tail(n int) []byte {
	if n <= 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.n == 0 {
		return nil
	}
	if n > r.n {
		n = r.n
	}
	out := make([]byte, n)
	start := (r.w - n + len(r.buf)) % len(r.buf)
	if start+n <= len(r.buf) {
		copy(out, r.buf[start:start+n])
	} else {
		first := len(r.buf) - start
		copy(out[:first], r.buf[start:])
		copy(out[first:], r.buf[:n-first])
	}
	return out
}

// Len returns the number of bytes currently held.
func (r *RingBuffer) Len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.n
}

// Cap returns the buffer capacity in bytes.
func (r *RingBuffer) Cap() int { return len(r.buf) }

// reset starts a fresh diagnostic tail after the old child is reaped.
func (r *RingBuffer) reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.n, r.w = 0, 0
}

// LogWriter drains an instance's stdout and stderr pipes concurrently into
// the per-instance log file under paths.LogsDir() and into bounded
// diagnostic rings (ARCHITECTURE.md §7 step 4: "Drain stdout and stderr
// continuously into per-instance logs and a bounded diagnostic ring").
//
// The combined ring backs ProcessHandle.LogTail; the stderr-only ring
// backs adapters.Adapter.ParseError classification. The log file is opened
// in append mode with 0600 permissions, so retry attempts of one Start call
// and the last failed start all remain readable by `llmmgr logs`.
type LogWriter struct {
	path string
	ring *RingBuffer
	err  *RingBuffer

	mu     sync.Mutex
	f      *os.File
	closed bool
}

// NewLogWriter opens (creating if needed) the per-instance log file
// <logDir>/<instanceID>.log in append mode with 0600 permissions.
// ringBytes <= 0 selects DefaultRingBytes for both rings.
func NewLogWriter(logDir, instanceID string, ringBytes int) (*LogWriter, error) {
	if err := config.ValidateSegment(instanceID); err != nil {
		return nil, fmt.Errorf("supervisor: invalid instance id %q: %w", instanceID, err)
	}
	if logDir == "" {
		return nil, fmt.Errorf("supervisor: empty log directory for instance %q", instanceID)
	}
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return nil, fmt.Errorf("supervisor: create log dir %q: %w", logDir, err)
	}
	path := filepath.Join(logDir, instanceID+".log")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, fmt.Errorf("supervisor: open log %q: %w", path, err)
	}
	return &LogWriter{
		path: path,
		ring: NewRingBuffer(ringBytes),
		err:  NewRingBuffer(ringBytes),
		f:    f,
	}, nil
}

// Path returns the per-instance log file path.
func (w *LogWriter) Path() string { return w.path }

// StdoutWriter returns the io.Writer that stdout is drained into. Assign it
// to exec.Cmd.Stdout: the os/exec pipeline copying then runs concurrently
// with stderr draining, and cmd.Wait() only returns after both drains
// completed, so no log byte is ever lost before the exit is observed.
func (w *LogWriter) StdoutWriter() *logPipe { return &logPipe{w: w, stderr: false} }

// StderrWriter returns the io.Writer that stderr is drained into; stderr is
// additionally captured in the stderr-only ring for ParseError.
func (w *LogWriter) StderrWriter() *logPipe { return &logPipe{w: w, stderr: true} }

// logPipe is one pipe drain endpoint of a LogWriter. Writes are serialized
// through the LogWriter mutex so the interleaved stdout/stderr output stays
// coherent in the log file.
type logPipe struct {
	w      *LogWriter
	stderr bool
}

// Write implements io.Writer.
func (p *logPipe) Write(b []byte) (int, error) {
	p.w.mu.Lock()
	defer p.w.mu.Unlock()
	if p.w.closed {
		return 0, os.ErrClosed
	}
	if p.w.f != nil {
		if _, err := p.w.f.Write(b); err != nil {
			return 0, err
		}
	}
	_, _ = p.w.ring.Write(b)
	if p.stderr {
		_, _ = p.w.err.Write(b)
	}
	return len(b), nil
}

// Note appends one supervisor-generated diagnostic line (for example an
// ephemeral-port retry marker) to the log file and the combined ring.
func (w *LogWriter) Note(format string, args ...any) {
	line := fmt.Sprintf(format, args...) + "\n"
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.f != nil && !w.closed {
		_, _ = w.f.WriteString(line)
	}
	_, _ = w.ring.Write([]byte(line))
}

// Tail returns the most recent up to n bytes of the combined diagnostic
// ring (stdout + stderr interleaved).
func (w *LogWriter) Tail(n int) string { return string(w.ring.Tail(n)) }

// StderrTail returns the most recent up to n bytes of the stderr-only ring,
// the input bounded stderr tail for adapters.Adapter.ParseError.
func (w *LogWriter) StderrTail(n int) string { return string(w.err.Tail(n)) }

// Close flushes and closes the log file. It is idempotent. Callers must not
// write afterwards: it is invoked once the single process waiter reaped the
// child (all pipe drains completed) or when a Start attempt aborted.
func (w *LogWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil
	}
	w.closed = true
	if w.f == nil {
		return nil
	}
	err := w.f.Sync()
	if cerr := w.f.Close(); err == nil {
		err = cerr
	}
	w.f = nil
	if err != nil {
		return fmt.Errorf("supervisor: close log %q: %w", w.path, err)
	}
	return nil
}
