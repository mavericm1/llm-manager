package supervisor

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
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
