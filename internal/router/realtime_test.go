package router

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func realtimeRequest(target string) *http.Request {
	r, _ := http.NewRequest("GET", target+"/v1/realtime?model=org%2Fvoice", nil)
	r.Header.Set("Upgrade", "websocket")
	r.Header.Set("Connection", "Upgrade")
	r.Header.Set("Sec-WebSocket-Version", "13")
	r.Header.Set("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
	r.Header.Set("Authorization", "Bearer test")
	return r
}

func TestRealtimeCloseFrames(t *testing.T) {
	// A data frame may contain the same bytes as a Close. Neither payloads
	// nor incomplete frames establish an orderly shutdown.
	long := append([]byte{0x82, 127, 0, 0, 0, 0, 0, 1, 0, 0}, bytes.Repeat([]byte{0x88, 0}, 1<<15)...)
	medium := append([]byte{0x82, 126, 0, 126}, make([]byte, 126)...)
	for _, tc := range []struct {
		name   string
		wire   []byte
		closed bool
	}{
		{"empty", nil, false},
		{"fragmented", []byte{1, 2, 0x88, 0, 0x89, 0, 0x80, 0, 0x88, 0}, true},
		{"payload", long, false},
		{"extended", append(bytes.Clone(long), 0x88, 2, 3, 232), true},
		{"medium", append(medium, 0x88, 0), true},
		{"masked-server", []byte{0x88, 0x80, 1, 2, 3, 4}, false},
		{"partial-code", []byte{0x88, 2, 3}, false},
		{"bad-length", []byte{0x88, 1, 0}, false},
		{"overflow", []byte{0x82, 127, 255, 255, 255, 255, 255, 255, 255, 255, 0x88, 0}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, size := range []int{1, 3, 4096, 1 << 17} {
				stream := realtimeReader{Reader: bytes.NewReader(tc.wire)}
				var out bytes.Buffer
				_, err := io.CopyBuffer(struct{ io.Writer }{&out}, &stream, make([]byte, size))
				if err != nil || !bytes.Equal(out.Bytes(), tc.wire) || stream.closed != tc.closed {
					t.Fatalf("buffer %d: closed = %t, forwarded %d of %d bytes, error %v", size, stream.closed, out.Len(), len(tc.wire), err)
				}
			}
		})
	}
}

func TestRealtimeUpgrade(t *testing.T) {
	for _, mode := range []string{"close", "half-close", "disconnect", "shutdown", "failed", "blocked", "lost", "lost-client-fin", "lost-client-close", "lost-client-reset"} {
		t.Run(mode, func(t *testing.T) {
			releaseBackend := make(chan struct{})
			defer close(releaseBackend)
			up := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" || r.URL.Path != "/v1/realtime" || r.URL.Query().Get("model") != "org/voice" {
					t.Error("unsafe upstream request")
				}
				if mode == "failed" {
					http.Error(w, "private details", 400)
					return
				}
				c, b, err := http.NewResponseController(w).Hijack()
				if err != nil {
					t.Error(err)
					return
				}
				defer func() { _ = c.Close() }()
				_, _ = b.WriteString("HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n")
				_ = b.Flush()
				if mode == "blocked" {
					_, _ = io.CopyN(c, zeroStream{}, 32<<20)
					return
				}
				buf := make([]byte, 6)
				_, readErr := io.ReadFull(b, buf)
				if mode == "lost-client-reset" {
					// The backend lost its listener and reset this connection
					// without acknowledging the client Close.
					if readErr != nil || string(buf) != "\x88\x80abcd" {
						t.Errorf("expected masked Close before reset, got %x, err %v", buf, readErr)
					}
					if err := c.(*net.TCPConn).SetLinger(0); err != nil {
						t.Error(err)
					}
					return
				}
				if readErr == nil && string(buf) == "\x88\x80abcd" && mode != "lost-client-close" {
					_, _ = c.Write([]byte{0x88, 0})
				}
				if mode == "lost-client-close" {
					// Read the client's FIN, then send a bare FIN instead
					// of acknowledging Close.
					_, _ = io.Copy(io.Discard, b)
				}
				if mode == "lost-client-fin" {
					// Hold the accepted connection open until the client FIN
					// has made the router close both relays.
					<-releaseBackend
				}
			}))
			var connections atomic.Int32
			up.Config.ConnState = func(_ net.Conn, state http.ConnState) {
				if state == http.StateNew {
					connections.Add(1)
				}
			}
			up.Start()
			defer up.Close()
			l, _ := newRecordingLoader(t, fake.LoaderConfig{})
			entry := nativeEntry(t, "org/voice", Realtime)
			if len(entry.Operations()) != 1 || entry.Operations()[0] != "GET /v1/realtime" {
				t.Fatal(entry.Operations())
			}
			missing := nativeEntry(t, "missing", Realtime)
			missing.Provisioned = false
			alias := entry
			alias.PublicID, alias.Workload.PublicModelID = "other", "other"
			rt, srv := testRouter(t, Config{APIKey: "test"}, nativeLoader{l, up.URL}, entry, alias, missing, nativeEntry(t, "plain", Responses))
			for bad, want := range map[string]int{
				"Origin": 400, "Sec-WebSocket-Protocol": 400, "Sec-WebSocket-Key": 400,
				"auth": 401, "duplicate": 400, "HEAD": 405, "missing": 503, "plain": 400, "unknown": 404,
			} {
				req := realtimeRequest(srv.URL)
				switch bad {
				case "missing", "plain", "unknown":
					req.URL.RawQuery = "model=" + bad
				case "duplicate":
					req.URL.RawQuery += "&model=x"
				case "auth":
					req.Header.Del("Authorization")
				case "HEAD":
					req.Method = "HEAD"
				default:
					req.Header.Set(bad, "invalid")
				}
				resp, err := srv.Client().Do(req)
				if err != nil {
					t.Fatal(err)
				}
				_ = resp.Body.Close()
				if resp.StatusCode != want {
					t.Errorf("%s: got %d want %d", bad, resp.StatusCode, want)
				}
			}
			if l.startCount() != 0 {
				t.Fatal("invalid handshake caused load")
			}
			before := rt.MetricsSnapshot().RequestsTotal
			req := realtimeRequest(srv.URL)
			req.Header.Set("Cookie", "secret")
			resp, err := srv.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = resp.Body.Close() }()
			if mode == "failed" {
				if resp.StatusCode != 502 {
					t.Fatalf("failed backend returned %d", resp.StatusCode)
				}
				return
			}
			open := rt.MetricsSnapshot()
			if resp.StatusCode != 101 || open.InFlightRequests != 1 || open.RequestsTotal != before+1 {
				t.Fatalf("upgrade %d, in flight = %d, new requests = %d", resp.StatusCode, open.InFlightRequests, open.RequestsTotal-before)
			}
			if mode == "close" || mode == "half-close" {
				alt := realtimeRequest(srv.URL)
				alt.URL.RawQuery = "model=other"
				res, err := srv.Client().Do(alt)
				if err != nil {
					t.Fatal(err)
				}
				_ = res.Body.Close()
				if res.StatusCode != 409 {
					t.Errorf("alias status %d", res.StatusCode)
				}
				_, err = io.WriteString(resp.Body.(io.Writer), "\x88\x80abcd")
				if err != nil {
					t.Fatal(err)
				}
				if mode == "half-close" {
					if err := resp.Body.(interface{ CloseWrite() error }).CloseWrite(); err != nil {
						t.Fatal(err)
					}
				}
				var p [2]byte
				if _, err := io.ReadFull(resp.Body, p[:]); err != nil || p != [2]byte{0x88, 0} {
					t.Fatal(p, err)
				}
			}
			clientClose := mode == "lost-client-close" || mode == "lost-client-reset"
			if mode == "lost-client-fin" || clientClose {
				_ = up.Listener.Close()
				if clientClose {
					// A client can finish writing Close before it notices
					// that the backend has stopped accepting connections.
					if _, err := io.WriteString(resp.Body.(io.Writer), "\x88\x80abcd"); err != nil {
						t.Fatal(err)
					}
				}
				if err := resp.Body.(interface{ CloseWrite() error }).CloseWrite(); err != nil {
					t.Fatal(err)
				}
				if clientClose {
					if _, err := io.Copy(io.Discard, resp.Body); err != nil {
						t.Fatal(err)
					}
				}
			}
			if mode == "lost" {
				// Lose the listener mid-session. A ping unblocks the backend
				// read and it exits without sending a close frame.
				_ = up.Listener.Close()
				if _, err := io.WriteString(resp.Body.(io.Writer), "\x89\x80abcd"); err != nil {
					t.Fatal(err)
				}
				if b, err := io.ReadAll(resp.Body); err != nil || len(b) != 0 {
					t.Fatalf("expected EOF, got %q, %v", b, err)
				}
			}
			if mode == "shutdown" || mode == "blocked" {
				ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
				defer cancel()
				if err := rt.Close(ctx); err != nil {
					t.Fatal(err)
				}
			} else {
				_ = resp.Body.Close()
			}
			// Releasing the slot and observing the stream duration both
			// precede the handler's final request counter. Wait for all
			// admitted requests, including the earlier invalid model IDs.
			ended := waitMetrics(t, rt, "release and request outcomes", func(s MetricsSnapshot) bool {
				return s.InFlightRequests == 0 && s.RequestsFailed+s.RequestsSucceeded == s.RequestsTotal &&
					endpointTiming(t, s, "/v1/realtime").Stream != nil
			})
			ep := endpointTiming(t, ended, "/v1/realtime")
			if ep.Admission == nil || ep.Stream.Count != 1 || ep.FirstBody != nil {
				t.Fatalf("WebSocket timing: %+v", ep)
			}
			switch mode {
			case "lost", "lost-client-fin", "lost-client-close", "lost-client-reset":
				if rt.sched.statusFor(entry) != StatusFailed || ended.RequestsFailed != ended.RequestsTotal || l.startCount() != 1 {
					t.Fatalf("lost session: model = %s, failures = %d/%d, starts = %d", rt.sched.statusFor(entry), ended.RequestsFailed, ended.RequestsTotal, l.startCount())
				}
			case "close", "half-close":
				if rt.sched.statusFor(entry) != StatusReady || ended.RequestsSucceeded != 1 {
					t.Fatal("clean WebSocket close treated as engine failure")
				}
				up.Close()
				if got := connections.Load(); got != 1 {
					t.Fatalf("orderly session used %d backend connections, want only the upgrade", got)
				}
			}
		})
	}
}

type zeroStream struct{}

func (zeroStream) Read(p []byte) (int, error) { clear(p); return len(p), nil }

func TestRealtimeLostListenerDuringUpgrade(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, "org/voice", Realtime)
	rt, srv := testRouter(t, Config{APIKey: "test"}, loader, entry)
	l, err := rt.sched.Acquire(t.Context(), entry)
	if err != nil {
		t.Fatal(err)
	}
	refuseResidentConnections(rt, loader.handle(0))
	l.Release()
	resp, err := srv.Client().Do(realtimeRequest(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway || rt.sched.statusFor(entry) != StatusFailed || loader.startCount() != 1 {
		t.Fatalf("upgrade = %d, model = %s, starts = %d", resp.StatusCode, rt.sched.statusFor(entry), loader.startCount())
	}
}

func TestRealtimeQueuedShutdown(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartDelay: time.Minute})
	rt, srv := testRouter(t, Config{APIKey: "test"}, loader, nativeEntry(t, "org/voice", Realtime))
	result := make(chan int, 1)
	go func() {
		resp, err := srv.Client().Do(realtimeRequest(srv.URL))
		if err != nil {
			result <- 0
			return
		}
		_ = resp.Body.Close()
		result <- resp.StatusCode
	}()
	waitMetrics(t, rt, "queued session", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if err := rt.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if status := <-result; status != 503 {
		t.Fatalf("shutdown status %d", status)
	}
}
