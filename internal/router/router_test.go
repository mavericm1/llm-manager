package router

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
)

func TestHealthzIndependentOfColdModelState(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "cold",
		Workload:     newTestWorkload(t, "cold", "cold"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	// No model has ever been loaded: healthz still reports healthy.
	resp, err := srv.Client().Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("GET /healthz = %d, want 200: %s", resp.StatusCode, body)
	}
	var parsed struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil || parsed.Status != "ok" {
		t.Errorf("healthz body = %s (err %v), want status ok", body, err)
	}
}

func TestUnbufferedSSEStreaming(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{
			ChatReply:    "alpha beta gamma delta epsilon zeta",
			StreamChunks: 6,
			ChunkDelay:   90 * time.Millisecond,
		},
	})
	entry := CatalogEntry{
		PublicID:     "streamy",
		Workload:     newTestWorkload(t, "streamy", "streamy"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(chatBody("streamy", true)))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("POST stream = %d, want 200: %s", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Errorf("Content-Type = %q, want text/event-stream", ct)
	}

	// Read SSE frames incrementally: with FlushInterval -1 the chunks must
	// arrive spread over time (unbuffered), not all at the end.
	scanner := bufio.NewScanner(resp.Body)
	var firstData, lastData time.Time
	chunks := 0
	sawDone := false
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		now := time.Now()
		if strings.Contains(line, "[DONE]") {
			sawDone = true
			lastData = now
			continue
		}
		chunks++
		if firstData.IsZero() {
			firstData = now
		}
		lastData = now
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read stream: %v", err)
	}
	if chunks < 4 {
		t.Errorf("received %d SSE chunks, want >= 4", chunks)
	}
	if !sawDone {
		t.Error("stream did not end with data: [DONE]")
	}
	// 6 chunks × 90ms delay: an unbuffered proxy spreads them over
	// hundreds of milliseconds; a buffering proxy delivers them at once.
	spread := lastData.Sub(firstData)
	if spread < 200*time.Millisecond {
		t.Errorf("SSE chunk spread = %v, want >= 200ms (unbuffered streaming)", spread)
	}
}

func TestStreamCancellationPropagatesAndReleasesInFlight(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{
			ChatReply:    "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10",
			StreamChunks: 10,
			ChunkDelay:   150 * time.Millisecond,
		},
	})
	entry := CatalogEntry{
		PublicID:     "cancel-stream",
		Workload:     newTestWorkload(t, "cancel-stream", "cancel-stream"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	rt, srv := testRouter(t, Config{}, loader, entry)

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(chatBody("cancel-stream", true)))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}

	// Read the first chunk, then disconnect mid-stream.
	scanner := bufio.NewScanner(resp.Body)
	gotFirst := false
	for scanner.Scan() {
		if strings.HasPrefix(scanner.Text(), "data: {") {
			gotFirst = true
			break
		}
	}
	if !gotFirst {
		t.Fatal("no SSE chunk received before cancellation")
	}
	active := waitMetrics(t, rt, "first response while streaming", func(s MetricsSnapshot) bool {
		return endpointTiming(t, s, "/v1/chat/completions").FirstBody != nil
	})
	before := endpointTiming(t, active, "/v1/chat/completions")
	if before.Stream != nil || before.FirstBody.Count != 1 {
		t.Fatalf("premature stream completion or duplicate first body: %+v", before)
	}
	cancel()
	_ = resp.Body.Close()

	// The engine observes the client disconnect...
	h := loader.handle(0)
	if h == nil {
		t.Fatal("engine was never started")
	}
	deadline := time.After(5 * time.Second)
	for h.Server().Cancellations() < 1 {
		select {
		case <-deadline:
			t.Fatal("fake engine never observed the client cancellation")
		case <-time.After(10 * time.Millisecond):
		}
	}

	// ...and the in-flight reference is released back to 0 once the
	// proxy terminates the stream.
	for inFlightOf(t, rt) != 0 {
		select {
		case <-deadline:
			t.Fatalf("inFlight = %d after cancellation, want 0", inFlightOf(t, rt))
		case <-time.After(10 * time.Millisecond):
		}
	}

	ended := waitMetrics(t, rt, "interrupted stream lifetime", func(s MetricsSnapshot) bool {
		return endpointTiming(t, s, "/v1/chat/completions").Stream != nil
	})
	after := endpointTiming(t, ended, "/v1/chat/completions")
	if after.Stream.Count != 1 || after.FirstBody.Count != 1 || after.FirstBody.SumSeconds != before.FirstBody.SumSeconds {
		t.Fatalf("first body changed on disconnect: %+v", after)
	}

	// The resident stays usable afterwards (no replay, no stuck lease).
	resp2, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(chatBody("cancel-stream", false)))
	if err != nil {
		t.Fatalf("POST after cancellation: %v", err)
	}
	body, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Errorf("POST after cancellation = %d, want 200: %s", resp2.StatusCode, body)
	}
}

func TestModelIDTranslationRewritesBody(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "deterministic reply"},
	})
	// The fake adapter's TranslateModelID returns the primary weights file
	// name — different from the public ID → the body must be rewritten.
	entry := CatalogEntry{
		PublicID:     "public-id",
		Workload:     newTestWorkload(t, "weights-file", "public-id"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
		Adapter:      fake.NewAdapter(fake.AdapterConfig{}),
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("public-id", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST = %d, want 200: %s", resp.StatusCode, body)
	}
	// The engine saw the translated model ID, not the public one.
	h := loader.handle(0)
	if h == nil {
		t.Fatal("engine was never started")
	}
	if got := h.Server().LastModel(); got != "weights-file.gguf" {
		t.Errorf("engine saw model %q, want %q (translated)", got, "weights-file.gguf")
	}
}

func TestModelIDTranslationNoRewriteWhenEqual(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	// An adapter whose TranslateModelID returns the public ID unchanged:
	// the bounded body bytes are preserved verbatim.
	entry := CatalogEntry{
		PublicID:     "same-id",
		Workload:     newTestWorkload(t, "same-id", "same-id"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
		Adapter:      &echoAdapter{Adapter: fake.NewAdapter(fake.AdapterConfig{})},
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("same-id", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST = %d, want 200: %s", resp.StatusCode, body)
	}
	h := loader.handle(0)
	if got := h.Server().LastModel(); got != "same-id" {
		t.Errorf("engine saw model %q, want unchanged same-id", got)
	}
}

// echoAdapter is a minimal adapters.Adapter that echoes the public ID
// unchanged (no translation), embedded over the fake adapter.
type echoAdapter struct {
	*fake.Adapter
}

func (echoAdapter) TranslateModelID(publicID string, _ adapters.Workload) string {
	return publicID
}

func TestHTTPErrorMapping(t *testing.T) {
	t.Parallel()
	// 504: load timeout through the HTTP surface.
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: 3 * time.Second})
	entry := CatalogEntry{
		PublicID:     "slowload",
		Workload:     newTestWorkload(t, "slowload", "slowload"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{LoadTimeout: 120 * time.Millisecond}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("slowload", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("slow load = %d, want 504: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "load_timeout" {
		t.Errorf("error code = %v, want load_timeout", env.Error.Code)
	}
}

func TestProxyFailuresAreVisibleWithoutPrivateDetails(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = io.WriteString(w, "private backend response")
	}))
	defer backend.Close()
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"unreachable", &net.OpError{Op: "dial", Err: errors.New("private address")}, "could not connect to the resident engine"},
		{"upstream canceled", context.Canceled, "resident engine request was canceled"},
		{"disconnected", io.EOF, "resident engine closed the connection"},
		{"invalid response", nil, "resident engine returned an invalid response"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tr := newProxyTransport()
			defer tr.CloseIdleConnections()
			if tc.err != nil {
				tr.DialContext = func(context.Context, string, string) (net.Conn, error) {
					return nil, tc.err
				}
			}
			rt := Router{transport: tr}
			w := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			rt.proxyTo(inferenceRoutes[0], w, req, proxyTarget{address: backend.URL}, strings.NewReader("{}"), 2, nil,
				func(*http.Response) error { return errors.New("private parser error") })
			if w.Code != http.StatusBadGateway {
				t.Fatalf("status %d, want 502: %s", w.Code, w.Body)
			}
			got := decodeError(t, w.Body.Bytes()).Error
			if got.Code == nil || *got.Code != "upstream_error" || !strings.Contains(got.Message, tc.want) ||
				strings.Contains(got.Message, "private") || strings.Contains(got.Message, backend.URL) {
				t.Fatalf("unexpected upstream diagnostic: %s", w.Body)
			}
		})
	}
}

func TestStreamConnectionLifetime(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		engine           string
		closeAfterStream bool
	}{
		{"llamAmpere", true},
		{"ik_llama.cpp", true},
		{"prism-llama.cpp", true},
		{"llama-cpp-turboquant", true},
		{"llama.cpp", false},
		{"seppia", false},
	} {
		t.Run(tc.engine, func(t *testing.T) {
			// A server may send the final chunk before it closes its socket.
			// Check the actual engine request without racing the TCP close.
			var calls atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				// A server that closes before consuming the POST can reset
				// the writer before it reads the response, even on loopback.
				if _, err := io.Copy(io.Discard, r.Body); err != nil {
					t.Error(err)
					return
				}
				stream := n == 1 || n == 3
				if want := stream && tc.closeAfterStream; r.Close != want {
					t.Errorf("engine request %d Close = %t, want %t", n, r.Close, want)
				}
				if stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: {\"type\":\"message_stop\"}\n\n")
					return
				}
				_, _ = io.WriteString(w, `{"type":"message"}`)
			}))
			defer backend.Close()
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			entry := nativeEntry(t, "model", Messages)
			entry.Workload.Engine.Name = tc.engine
			_, srv := testRouter(t, Config{}, nativeLoader{loader, backend.URL}, entry)
			for _, body := range []string{
				`{"stream":true,"model":"model"}`,
				`{"model":"model","tool":{"stream":true}}`,
				`{"model":"model","stre\u0061m":true}`,
				`{"model":"model","stream":false}`,
			} {
				resp := postJSON(t, srv, "/v1/messages", body)
				_, err := io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
				if err != nil || resp.StatusCode != 200 || resp.Close {
					t.Fatalf("client status=%d, Close=%t, err=%v", resp.StatusCode, resp.Close, err)
				}
			}
			if calls.Load() != 4 || loader.startCount() != 1 {
				t.Fatalf("got %d requests, %d loads", calls.Load(), loader.startCount())
			}
		})
	}
}

func TestLostResidentDrainsBeforeAdmittingWaiters(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, "lost", 0)
	entry.Workload.Options.ParallelSlots = 2
	rt, srv := testRouter(t, Config{}, loader, entry)
	// One stream is still draining. The listener has disappeared, but
	// the supervisor hasn't finished reaping the child and releasing its lease.
	stream, err := rt.sched.Acquire(t.Context(), entry)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Release()
	first := loader.handle(0)
	refuseResidentConnections(rt, first)
	status, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("lost", false), nil)
	if status != http.StatusBadGateway || rt.sched.statusFor(entry) != StatusFailed {
		t.Fatalf("request = %d, model = %s, want 502 and failed", status, rt.sched.statusFor(entry))
	}
	if first.State() != adapters.StateReady || loader.startCount() != 1 {
		t.Fatal("stopped an active stream or replayed the failed request")
	}
	if _, err := rt.sched.acquire(t.Context(), entry, admissionOptions{noAutoload: true}); !errors.Is(err, errNotLoaded) {
		t.Fatalf("no-autoload acquire = %v", err)
	}
	done := make(chan error, 1)
	go func() {
		next, err := rt.sched.Acquire(t.Context(), entry)
		if err == nil {
			next.Release()
		}
		done <- err
	}()
	waitMetrics(t, rt, "wait for failed resident to drain", func(m MetricsSnapshot) bool {
		return m.QueuedWaiters == 1 && m.InFlightRequests == 1
	})
	stream.Release()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if first.State() != adapters.StateStopped || loader.startCount() != 2 || rt.sched.statusFor(entry) != StatusReady {
		t.Fatalf("first = %s, starts = %d, model = %s", first.State(), loader.startCount(), rt.sched.statusFor(entry))
	}
	status, _ = nativePost(t, srv, "/v1/chat/completions", chatBody("lost", false), nil)
	if status != http.StatusOK || loader.startCount() != 2 {
		t.Fatalf("next request = %d, starts = %d", status, loader.startCount())
	}
	if evicted := rt.MetricsSnapshot().EvictionsTotal; evicted != 0 {
		t.Fatalf("failed listener drain recorded %d evictions", evicted)
	}
}

func TestListenerCheckHoldsAdmission(t *testing.T) {
	for _, refused := range []bool{false, true} {
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		entry := nativeEntry(t, "checking", 0)
		entry.Workload.Options.ParallelSlots = 2
		rt, _ := testRouter(t, Config{}, loader, entry)
		acquire := func() *Lease {
			t.Helper()
			l, err := rt.sched.Acquire(t.Context(), entry)
			if err != nil {
				t.Fatal(err)
			}
			return l
		}
		checking, other := acquire(), acquire()
		started, resume := make(chan struct{}), make(chan struct{})
		done := make(chan bool, 1)
		go func() {
			defer checking.Release()
			done <- checking.checkListener(t.Context(), "server", func(ctx context.Context, _ string) error {
				close(started)
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-resume:
				}
				if refused {
					return syscall.ECONNREFUSED
				}
				return nil
			})
		}()
		<-started
		next := make(chan error, 1)
		go func() {
			l, err := rt.sched.Acquire(t.Context(), entry)
			if err == nil {
				l.Release()
			}
			next <- err
		}()
		waitMetrics(t, rt, "one queued", func(m MetricsSnapshot) bool { return m.QueuedWaiters == 1 })
		// A different request frees a slot before the dial finishes.
		other.Release()
		queued := rt.MetricsSnapshot().QueuedWaiters
		close(resume)
		if lost := <-done; lost != refused || queued != 1 {
			t.Fatalf("refused=%t: lost=%t, waiters during check=%d", refused, lost, queued)
		}
		if err := <-next; err != nil {
			t.Fatal(err)
		}
		want := 1
		if refused {
			want = 2
		}
		if starts := loader.startCount(); starts != want {
			t.Fatalf("refused=%t: engine starts=%d, want %d", refused, starts, want)
		}
	}
}

func TestConcurrentListenerChecks(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		lost bool
	}{
		{"refused", syscall.ECONNREFUSED, true},
		{"listening", nil, false},
		{"timeout", context.DeadlineExceeded, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				slot := &residentSlot{key: "x", state: slotReady, handle: &benchHandle{}}
				s := &scheduler{slots: map[string]*residentSlot{slot.key: slot}}
				l := &Lease{key: slot.key, s: s, handle: slot.handle}
				unblock := make(chan struct{})
				var calls atomic.Int32
				probe := func(context.Context, string) error {
					calls.Add(1)
					<-unblock
					return tc.err
				}
				const active = 32
				results := make(chan bool, active)
				for range active {
					go func() { results <- l.checkListener(t.Context(), "server", probe) }()
				}
				synctest.Wait()
				if calls.Load() != 1 || len(results) != 0 || !s.mu.TryLock() {
					t.Fatal("expected one shared dial, no release, and no scheduler lock")
				}
				s.mu.Unlock()
				ctx, cancel := context.WithCancel(t.Context())
				canceled := make(chan bool, 1)
				go func() { canceled <- l.checkListener(ctx, "server", probe) }()
				synctest.Wait()
				cancel()
				if <-canceled {
					t.Fatal("canceled waiter reported a loss")
				}
				close(unblock)
				for range active {
					if <-results != tc.lost {
						t.Fatal("inconsistent result across leases")
					}
				}
				if slot.unreachable != tc.lost || slot.draining != tc.lost || slot.listenerCheck != nil {
					t.Fatal("incorrect listener state")
				}
				// Later disconnects share one follow-up if the first dial
				// didn't confirm loss. A new disconnect needs a new check.
				want := int32(3)
				if tc.lost {
					want = 1
				}
				if l.checkListener(t.Context(), "server", probe) != tc.lost || calls.Load() != want {
					t.Fatalf("got %d dials, want %d", calls.Load(), want)
				}
			})
		})
	}
}

func TestDisconnectDuringListenerCheck(t *testing.T) {
	for _, first := range []error{nil, context.DeadlineExceeded} {
		synctest.Test(t, func(t *testing.T) {
			slot := &residentSlot{key: "x", state: slotReady, handle: &benchHandle{}}
			s := &scheduler{slots: map[string]*residentSlot{slot.key: slot}}
			l := &Lease{key: slot.key, s: s, handle: slot.handle}
			early, late := make(chan struct{}), make(chan struct{})
			var calls atomic.Int32
			probe := func(context.Context, string) error {
				if calls.Add(1) == 1 {
					<-early
					return first
				}
				<-late
				return syscall.ECONNREFUSED
			}
			owner := make(chan bool, 1)
			go func() { owner <- l.checkListener(t.Context(), "server", probe) }()
			synctest.Wait()
			// The engine dies after the first probe started. All later
			// disconnects must be checked against the new listener state.
			results := make(chan bool, 16)
			for range cap(results) {
				go func() { results <- l.checkListener(t.Context(), "server", probe) }()
			}
			synctest.Wait()
			close(early)
			synctest.Wait()
			if calls.Load() != 2 || len(results) != 0 || slot.hasCapacity() {
				t.Fatalf("initial result %v: %d calls, %d stale results, capacity %t", first, calls.Load(), len(results), slot.hasCapacity())
			}
			close(late)
			if <-owner {
				t.Fatal("initial probe did not observe a refusal")
			}
			for range cap(results) {
				if !<-results {
					t.Fatal("later disconnect missed listener loss")
				}
			}
			if calls.Load() != 2 || !slot.unreachable || !slot.draining || slot.listenerCheck != nil {
				t.Fatal("expected one shared follow-up and a drained listener")
			}
		})
	}
}

func TestListenerCheckCancellationAndReplacement(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		slot := &residentSlot{key: "x", state: slotReady, handle: &benchHandle{}}
		s := &scheduler{slots: map[string]*residentSlot{slot.key: slot}}
		l := &Lease{key: slot.key, s: s, handle: slot.handle}
		ctx, cancel := context.WithCancel(t.Context())
		owner := make(chan bool, 1)
		go func() {
			owner <- l.checkListener(ctx, "server", func(ctx context.Context, _ string) error {
				<-ctx.Done()
				return ctx.Err()
			})
		}()
		synctest.Wait()
		unblock := make(chan struct{})
		results := make(chan bool, 1)
		var retries atomic.Int32
		probe := func(context.Context, string) error {
			retries.Add(1)
			<-unblock
			return syscall.ECONNREFUSED
		}
		go func() { results <- l.checkListener(t.Context(), "server", probe) }()
		synctest.Wait()
		cancel()
		if <-owner {
			t.Fatal("canceled owner reported a loss")
		}
		synctest.Wait()
		// The supervisor can reap and replace a process before a dial returns.
		replacement := &residentSlot{key: slot.key, state: slotReady, handle: &benchHandle{}}
		s.mu.Lock()
		s.slots[slot.key] = replacement
		s.mu.Unlock()
		close(unblock)
		if !<-results || !l.checkListener(t.Context(), "server", probe) || retries.Load() != 1 {
			t.Fatal("a live waiter must retry once and an exited handle must not dial")
		}
		if !replacement.isReady() || replacement.unreachable {
			t.Fatal("old check drained the replacement")
		}
	})
}

func TestUnexpectedDisconnectKeepsListeningResident(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, "healthy", 0)
	rt, srv := testRouter(t, Config{}, loader, entry)
	var calls atomic.Int32
	rt.transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		if calls.Add(1) == 1 {
			return nil, io.EOF
		}
		return (&net.Dialer{}).DialContext(ctx, network, address)
	}
	for _, want := range []int{http.StatusBadGateway, http.StatusOK} {
		status, _ := nativePost(t, srv, "/v1/chat/completions", chatBody("healthy", false), nil)
		if status != want || loader.startCount() != 1 || rt.sched.statusFor(entry) != StatusReady {
			t.Fatalf("request = %d, want %d, starts = %d, model = %s", status, want, loader.startCount(), rt.sched.statusFor(entry))
		}
	}
}

func TestLostResidentDuringBufferedResponse(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
		api              NativeAPIs
	}{
		{"image", "/sdapi/v1/txt2img", `{"model":"x","prompt":"red"}`, Txt2Img},
		{"rerank", "/v1/rerank", `{"model":"x","query":"red","documents":["blue","red"],"return_documents":true}`, Rerank},
		{"alias", "/v1/chat/completions", chatBody("x", false), 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var calls atomic.Int32
			backend := httptest.NewUnstartedServer(nil)
			backend.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Length", "8192")
				_, _ = io.WriteString(w, `{"model":"private`)
				_ = http.NewResponseController(w).Flush()
				// Break one response, then lose the entire listener.
				if calls.Add(1) == 2 {
					_ = backend.Listener.Close()
				}
				panic(http.ErrAbortHandler)
			})
			backend.Start()
			defer backend.Close()
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			entry := nativeEntry(t, "x", tc.api)
			entry.Workload.Options.ParallelSlots = 2
			if tc.api == Rerank {
				entry.RankingMode, entry.Workload.Options.Embeddings = true, true
			}
			rt, srv := testRouter(t, Config{}, nativeLoader{loader, backend.URL}, entry)
			primary := entry
			if tc.api == 0 {
				primary.PublicID, primary.Workload.PublicModelID = "primary", "primary"
			}
			other, err := rt.sched.Acquire(t.Context(), primary)
			if err != nil {
				t.Fatal(err)
			}
			defer other.Release()
			for i, want := range []ModelStatus{StatusReady, StatusFailed} {
				code, body := nativePost(t, srv, tc.path, tc.body, nil)
				if code != http.StatusBadGateway || strings.Contains(body, "private") || !strings.Contains(body, "upstream_error") {
					t.Fatalf("unexpected response: %d %s", code, body)
				}
				if got := rt.sched.statusFor(entry); got != want || loader.startCount() != 1 || calls.Load() != int32(i+1) {
					t.Fatalf("model = %s, want %s, starts = %d, calls = %d", got, want, loader.startCount(), calls.Load())
				}
			}
		})
	}
}

func TestLostResidentDuringStream(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, "broken", 0)
	backend := httptest.NewUnstartedServer(nil)
	backend.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: first\n\n")
		_ = http.NewResponseController(w).Flush()
		_ = backend.Listener.Close()
		panic(http.ErrAbortHandler)
	})
	backend.Start()
	defer backend.Close()
	rt, srv := testRouter(t, Config{}, nativeLoader{loader, backend.URL}, entry)
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("broken", true))
	body, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err == nil || resp.StatusCode != http.StatusOK || string(body) != "data: first\n\n" {
		t.Fatalf("unexpected interrupted stream: %d, %q, %v", resp.StatusCode, body, err)
	}
	waitMetrics(t, rt, "interrupted stream", func(m MetricsSnapshot) bool {
		return m.RequestsFailed == 1 && m.InFlightRequests == 0
	})
	if rt.sched.statusFor(entry) != StatusFailed || loader.startCount() != 1 {
		t.Fatalf("model = %s, starts = %d, want failed without replay", rt.sched.statusFor(entry), loader.startCount())
	}
}

func TestHTTP429QueueFull(t *testing.T) {
	t.Parallel()
	gate, _ := newGateLoader(t)
	entry := CatalogEntry{
		PublicID:     "queuefull",
		Workload:     newTestWorkload(t, "queuefull", "queuefull"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{MaxQueueDepth: 2, LoadTimeout: 30 * time.Second}, gate, entry)

	// Request 1 holds the (gated) load; request 2 fills the queue;
	// request 3 must be rejected.
	done := make(chan struct{}, 2)
	go func() {
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody("queuefull", false))
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("request 1 = %d, want 200: %s", resp.StatusCode, body)
		}
		done <- struct{}{}
	}()
	gate.waitStarted(t)
	go func() {
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody("queuefull", false))
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("request 2 = %d, want 200: %s", resp.StatusCode, body)
		}
		done <- struct{}{}
	}()
	time.Sleep(150 * time.Millisecond)

	// Request 3 hits the full queue → 429 OpenAI-shaped.
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("queuefull", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("request 3 = %d, want 429: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "queue_full" {
		t.Errorf("error code = %v, want queue_full", env.Error.Code)
	}

	gate.open()
	<-done
	<-done
}

func TestHTTPBusyParallelSlotQueue(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name    string
		timeout time.Duration
		status  int
		code    string
	}{
		{"full and canceled", 30 * time.Second, http.StatusTooManyRequests, "queue_full"},
		{"expired", 250 * time.Millisecond, http.StatusGatewayTimeout, "queue_timeout"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entry := nativeEntry(t, "busy", 0)
			entry.Workload.Options.ParallelSlots = 1
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			rt, srv := testRouter(t, Config{MaxQueueDepth: 1, LoadTimeout: tc.timeout}, loader, entry)
			active := awaitLease(t, acquireAsync(t, rt, entry, true))
			defer active.Release()

			const path = "/v1/chat/completions"
			body := chatBody(entry.PublicID, false)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan struct{})
			if tc.status == http.StatusTooManyRequests {
				// Hold the only queue position with a cancelable HTTP request.
				req := httptest.NewRequestWithContext(ctx, http.MethodPost, path, strings.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				go func() {
					defer close(done)
					rt.Handler().ServeHTTP(httptest.NewRecorder(), req)
				}()
				waitMetrics(t, rt, "full ready-model queue", func(s MetricsSnapshot) bool {
					return s.QueuedWaiters == 1 && s.InFlightRequests == 1
				})
			}
			resp := postJSON(t, srv, path, body)
			data, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil || resp.StatusCode != tc.status {
				t.Fatalf("got %d (%v), want %d: %s", resp.StatusCode, err, tc.status, data)
			}
			if code := decodeError(t, data).Error.Code; code == nil || *code != tc.code {
				t.Fatalf("want %s: %s", tc.code, data)
			}
			if tc.status == http.StatusTooManyRequests {
				cancel()
				select {
				case <-done:
				case <-time.After(2 * time.Second):
					t.Fatal("canceled request stayed blocked")
				}
			}
			if s := rt.MetricsSnapshot(); s.QueuedWaiters != 0 || s.InFlightRequests != 1 {
				t.Fatalf("after cleanup: queued=%d active=%d", s.QueuedWaiters, s.InFlightRequests)
			}
			active.Release()
			resp = postJSON(t, srv, path, body)
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK || loader.startCount() != 1 {
				t.Fatalf("ready engine reuse: status=%d starts=%d", resp.StatusCode, loader.startCount())
			}
		})
	}
}

func TestMalformedModelFieldIs400(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "m400",
		Workload:     newTestWorkload(t, "m400", "m400"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	rt, srv := testRouter(t, Config{}, loader, entry)

	// An invalid document must not get as far as looking up an unknown
	// selector or starting the engine for an otherwise valid selector.
	for _, tc := range []struct{ path, body, code string }{
		{"/v1/chat/completions", `{"messages":[]}`, "missing_model"},
		{"/v1/chat/completions", `{"model":42,"messages":[]}`, "missing_model"},
		{"/v1/chat/completions", `{bad json`, "invalid_body"},
		{"/v1/chat/completions", `{"model":"unknown",}`, "invalid_body"},
		{"/v1/chat/completions", `{"model":"m400","messages":[}`, "invalid_body"},
		{"/v1/completions", `{"model":"m400"} {}`, "invalid_body"},
		{"/v1/embeddings", `[{"model":"m400"}]`, "invalid_body"},
		{"/v1/images/generations", `{"model":"m400","prompt":}`, "invalid_body"},
		{"/v1/images/edits", "{\"model\":\"m400\",\"prompt\":\"\xff\"}", "invalid_body"},
		{"/v1/responses", `{"model":"m400"} trailing`, "invalid_body"},
	} {
		code, raw := nativePost(t, srv, tc.path, tc.body, nil)
		if code != http.StatusBadRequest {
			t.Errorf("POST %s %q = %d, want 400: %s", tc.path, tc.body, code, raw)
			continue
		}
		detail := decodeError(t, []byte(raw)).Error
		if detail.Code == nil || *detail.Code != tc.code || (detail.Param != nil) != (tc.code == "missing_model") {
			t.Errorf("POST %s %q = %s, want %s", tc.path, tc.body, raw, tc.code)
		}
	}
	if got := rt.limiter.Reserved(); got != 0 {
		t.Errorf("reserved body bytes = %d after malformed requests", got)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for malformed bodies", got)
	}
}

func TestSharedAliasesUseResidentModelID(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := func(id string) CatalogEntry {
		return CatalogEntry{PublicID: id, Workload: newTestWorkload(t, "shared", id), Capabilities: fake.DefaultCapabilities(), Provisioned: true, Adapter: llama.NewAdapter(nil)}
	}
	_, srv := testRouter(t, Config{}, loader, entry("first"), entry("second"))
	for _, id := range []string{"first", "second"} {
		resp := postJSON(t, srv, "/v1/chat/completions", chatBody(id, false))
		var result struct {
			Model string `json:"model"`
		}
		err := json.NewDecoder(resp.Body).Decode(&result)
		_ = resp.Body.Close()
		if err != nil || result.Model != id {
			t.Fatalf("response model = %q, want %q (%v)", result.Model, id, err)
		}
		if resp.StatusCode != 200 || loader.startCount() != 1 || loader.handle(0).Server().LastModel() != "first" {
			t.Fatalf("wrong resident for %s: status %d, starts %d", id, resp.StatusCode, loader.startCount())
		}
	}
}
