package supervisor

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
)

func TestPollHealthListenerHandoff(t *testing.T) {
	for _, tc := range []struct {
		name              string
		closeFirst, prime bool
	}{
		{"new connection after loading", true, false},
		{"first connection from pool", false, true},
		{"same keepalive connection", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if requests.Add(1) == 1 {
					if tc.closeFirst {
						w.Header().Set("Connection", "close")
					}
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()
			adapter := helperAdapterFor("ready-after-ticks")
			if tc.prime {
				if res := adapter.HealthCheck(t.Context(), srv.URL); res.State != adapters.HealthLoading {
					t.Fatalf("prime health connection: %+v", res)
				}
			}
			// Another process briefly takes the listener between the 503 and
			// the next request. By the time it sends 200 the child has rebound.
			// Only a new connection (or the first one borrowed from the pool)
			// can have reached the other process during this handoff.
			var checks atomic.Int32
			res := pollEndpoint(t.Context(), adapter, srv.URL, 0, func() error {
				checks.Add(1)
				if requests.Load() == 1 {
					return errForeignListener
				}
				return nil
			})
			if tc.closeFirst || tc.prime {
				if res.State != adapters.HealthFailed || !errors.Is(res.Err, errForeignListener) {
					t.Fatalf("accepted foreign health response: %+v", res)
				}
			} else if res.State != adapters.HealthReady || checks.Load() != 2 {
				t.Fatalf("expected only first and final checks on a single connection, got %d: %+v", checks.Load(), res)
			}
		})
	}
}

func TestFailedBindPortAdapterDiagnostics(t *testing.T) {
	for _, diagnostic := range []string{
		"couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 9931",
		"couldn't bind to server socket: hostname=127.0.0.1 port=9931",
		"listen tcp 127.0.0.1:9931: bind: address already in use",
		"failed to bind to 0.0.0.0:9931",
		"could not bind localhost:9931",
		"EADDRINUSE on 127.0.0.1:9931",
		"bind on address ('127.0.0.1', 9931): [Errno 48] Address already in use",
	} {
		if got := failedBindPort(diagnostic); got != "9931" {
			t.Errorf("failedBindPort(%q) = %q, want 9931", diagnostic, got)
		}
	}
}

func TestTransientBindError(t *testing.T) {
	for _, tt := range []struct {
		name, diagnostic string
		retry            bool
	}{
		{"loopback", "bind 127.0.0.1:%d: address already in use", true},
		{"metrics", "metrics bind 127.0.0.1:1234: address already in use (engine %d)", false},
		{"unrelated-multiport", "engine port %d initialized, metrics bind 127.0.0.1:1234: address already in use", false},
		{"python", "[Errno 98] error while attempting to bind on address ('127.0.0.1', %d): [errno 98] address already in use", true},
		{"multiport", "metrics port 1234 initialized, bind 127.0.0.1:%d: address already in use", true},
		{"wildcard", "bind 0.0.0.0:%d: address already in use", true},
		{"localhost", "bind localhost:%d: address already in use", true},
		{"mapped", "bind [::ffff:127.0.0.1]:%d: address already in use", true},
		{"named-port", "address already in use on port %d", true},
		{"metrics-first", "metrics port 1234 initialized, address already in use on port %d", true},
		{"metrics-only", "engine port %d initialized, metrics: address already in use", false},
		{"metrics-tuple", "engine port %d initialized, bind ('127.0.0.1', 1234): address already in use", false},
		{"unrelated-after", "metrics: address already in use (engine port %d)", false},
		{"other-address", "bind 192.0.2.1:%d: address already in use", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			port, err := ReserveLoopbackPort()
			if err != nil {
				t.Fatal(err)
			}
			log, err := NewLogWriter(t.TempDir(), "bind", 0)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = log.Close() }()
			msg := fmt.Sprintf(tt.diagnostic, port)
			if _, err := fmt.Fprintln(log.StderrWriter(), msg); err != nil {
				t.Fatal(err)
			}
			a := vllm.Adapter{}
			if !a.ParseError(msg).Retryable {
				t.Fatalf("adapter didn't recognize %q", msg)
			}
			c := classifyStartFailure(a, log, port, nil)
			if c.Retryable != tt.retry {
				t.Errorf("retry=%t, class=%s, diagnostic=%q", c.Retryable, c.Class, msg)
			}
		})
	}
}

func TestOccupiedPortWithoutVisibleOwner(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	port := ln.Addr().(*net.TCPAddr).Port
	log, err := NewLogWriter(t.TempDir(), "bind", 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = log.Close() }()
	probeErr := fmt.Errorf("%w: lsof: exit status 1", errListenerCheck)
	c := classifyStartFailure(vllm.Adapter{}, log, port, probeErr)
	if c.Class != adapters.ErrClassAddressInUse || !c.Retryable {
		t.Errorf("occupied port with no listener identity returned retry=%t class=%s", c.Retryable, c.Class)
	}
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	if c := classifyStartFailure(vllm.Adapter{}, log, port, probeErr); c.Retryable {
		t.Errorf("ownership lookup failure on a free port was retried: %+v", c)
	}
}
