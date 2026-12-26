package supervisor

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http/httptrace"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// loopbackHost is the only host engines are spawned on in v1: one compiled
// engine executable per resident workload serves HTTP on an ephemeral
// loopback port (ARCHITECTURE.md §1 process boundary).
const loopbackHost = "127.0.0.1"

// ReserveLoopbackPort reserves an ephemeral 127.0.0.1 TCP port by listening
// on 127.0.0.1:0, reading the assigned port and closing the listener
// immediately before spawn (ARCHITECTURE.md §7 step 2: "Reserve an ephemeral
// 127.0.0.1 port, release it just before spawn, and retry boundedly on a
// confirmed bind race. The gap is a TOCTOU window"). The caller must treat
// the returned port as reserved only until the child binds it; a confirmed
// bind race is retried with a fresh port.
func ReserveLoopbackPort() (int, error) {
	l, err := net.Listen("tcp", loopbackHost+":0")
	if err != nil {
		return 0, fmt.Errorf("supervisor: reserve loopback port: %w", err)
	}
	tcpAddr, ok := l.Addr().(*net.TCPAddr)
	if !ok {
		_ = l.Close()
		return 0, fmt.Errorf("supervisor: reserved address %v is not a TCP address", l.Addr())
	}
	port := tcpAddr.Port
	if err := l.Close(); err != nil {
		return 0, fmt.Errorf("supervisor: release loopback port %d: %w", port, err)
	}
	if port <= 0 {
		return 0, fmt.Errorf("supervisor: reserved invalid port %d", port)
	}
	return port, nil
}

// endpointURL builds the engine base URL for a loopback port, e.g.
// "http://127.0.0.1:34567" (the frozen ProcessHandle.Endpoint form).
func endpointURL(port int) string {
	return fmt.Sprintf("http://%s:%d", loopbackHost, port)
}

var (
	errListenerCheck   = errors.New("listener ownership check failed")
	errForeignListener = errors.New("assigned port is listening outside the engine process group")
)

func pollHealth(ctx context.Context, adapter adapters.Adapter, pid, port int, interval time.Duration) adapters.HealthResult {
	return pollEndpoint(ctx, adapter, endpointURL(port), interval, func() error {
		if err := verifyListener(ctx, pid, port); err != nil {
			return fmt.Errorf("%w on port %d: %w", errListenerCheck, port, err)
		}
		return nil
	})
}

// A different listener can take over between probes while the engine loads.
// Check each new connection and the first one even if already pooled.
// Recheck before publishing readiness, even for a custom HTTP transport
// that does not implement tracing. Keep the checks in the probe goroutine
// so a child exit or startup deadline can interrupt them.
func pollEndpoint(ctx context.Context, adapter adapters.Adapter, endpoint string, interval time.Duration, check func() error) adapters.HealthResult {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var checked atomic.Bool
	ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			if checked.Swap(true) && info.Reused {
				return
			}
			if err := check(); err != nil {
				cancel(err)
			}
		},
	})
	var timer *time.Timer
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()
	for {
		res := adapter.HealthCheck(ctx, endpoint)
		err := context.Cause(ctx)
		if err == nil && res.State == adapters.HealthReady {
			err = check()
		}
		if err != nil {
			return adapters.HealthResult{State: adapters.HealthFailed, Message: err.Error(), Err: err}
		}
		if res.State != adapters.HealthLoading {
			return res
		}
		if timer == nil {
			timer = time.NewTimer(interval)
		} else {
			timer.Reset(interval)
		}
		select {
		case <-ctx.Done():
			return adapters.HealthResult{State: adapters.HealthFailed, Err: ctx.Err()}
		case <-timer.C:
		}
	}
}

// Accept host:port, Python's ('host', port), and the named port in
// llama-server's bind diagnostic. Match the endpoint next to the failure,
// since a single line can also report a different, working server.
const (
	bindHost     = `(?:\b(?:127\.0\.0\.1|0\.0\.0\.0|localhost)|\[::(?:ffff:127\.0\.0\.1)?\])`
	bindEndpoint = `(?:` + bindHost + `(?::\s*|["'],\s*)|\bport[ :=]+)([0-9]+)\b`
	bindConflict = `(?:address already in use|eaddrinuse|errno 98)`
	bindAction   = `(?:failed to|could not|couldn't) bind(?: (?:http|to) server socket)?`
	bindHostname = `(?:hostname[:=]\s*` + bindHost + `[\s,]+)?`
)

var (
	beforeConflict = regexp.MustCompile(`(?i)` + bindEndpoint + `\)?[:\s]*(?:bind:\s*|\[errno \d+\]\s*)?` + bindConflict)
	afterConflict  = regexp.MustCompile(`(?i)(?:` + bindConflict + `|` + bindAction + `)` +
		`[:,\s]*(?:(?:to|on|at|address)\s+)*` + bindHostname + `\(?["']?` + bindEndpoint)
)

func failedBindPort(line string) string {
	if match := beforeConflict.FindStringSubmatch(line); match != nil {
		return match[1]
	}
	if match := afterConflict.FindStringSubmatch(line); match != nil {
		return match[1]
	}
	return ""
}

// An ownership lookup can fail even when a wildcard listener answered
// the probe. Once the engine has been reaped, another successful TCP
// connection confirms a collision without trusting any HTTP response.
func listenerStillPresent(port int) bool {
	conn, err := net.DialTimeout("tcp4", net.JoinHostPort(loopbackHost, strconv.Itoa(port)), 200*time.Millisecond)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}

// A bind failure may reach stderr before a health connection succeeds.
// Only retry a diagnostic naming the assigned port or a port that is
// still occupied after reaping. Strip unrelated warnings from the error
// classification without discarding the original diagnostic tail.
func classifyStartFailure(adapter adapters.Adapter, lw *LogWriter, port int, probeErr error) adapters.ClassifiedError {
	tail := lw.StderrTail(stderrTailBytes)
	if errors.Is(probeErr, errForeignListener) || (errors.Is(probeErr, errListenerCheck) && listenerStillPresent(port)) {
		return adapters.ClassifiedError{
			Class: adapters.ErrClassAddressInUse, Retryable: true,
			Summary: "engine port already in use", StderrTail: tail,
		}
	}
	classified := adapter.ParseError(tail)
	if classified.Class != adapters.ErrClassAddressInUse {
		return classified
	}
	ln, err := net.Listen("tcp4", net.JoinHostPort(loopbackHost, strconv.Itoa(port)))
	if errors.Is(err, syscall.EADDRINUSE) {
		return classified
	}
	if err == nil {
		_ = ln.Close()
	}
	var filtered strings.Builder
	for line := range strings.SplitAfterSeq(tail, "\n") {
		if adapter.ParseError(line).Class != adapters.ErrClassAddressInUse {
			filtered.WriteString(line)
			continue
		}
		if failedBindPort(line) == strconv.Itoa(port) {
			return classified
		}
	}
	classified = adapter.ParseError(filtered.String())
	classified.StderrTail = tail
	return classified
}
