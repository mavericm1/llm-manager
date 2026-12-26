package router

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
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

func TestRealtimeUpgrade(t *testing.T) {
	for _, mode := range []string{"close", "half-close", "disconnect", "shutdown", "failed", "blocked", "lost", "lost-client-fin"} {
		t.Run(mode, func(t *testing.T) {
			releaseBackend := make(chan struct{})
			defer close(releaseBackend)
			up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
				if _, err := io.ReadFull(b, buf); err == nil && string(buf) == "\x88\x80abcd" {
					_, _ = c.Write([]byte{0x88, 0})
				}
				if mode == "lost-client-fin" {
					// Hold the accepted connection open until the client FIN
					// has made the router close both relays.
					<-releaseBackend
				}
			}))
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
			if resp.StatusCode != 101 || rt.MetricsSnapshot().InFlightRequests != 1 {
				t.Fatalf("upgrade %d", resp.StatusCode)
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
			failed := rt.MetricsSnapshot().RequestsFailed
			if mode == "lost-client-fin" {
				_ = up.Listener.Close()
				if err := resp.Body.(interface{ CloseWrite() error }).CloseWrite(); err != nil {
					t.Fatal(err)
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
			ended := waitMetrics(t, rt, "release", func(s MetricsSnapshot) bool {
				return s.InFlightRequests == 0 && endpointTiming(t, s, "/v1/realtime").Stream != nil
			})
			ep := endpointTiming(t, ended, "/v1/realtime")
			if ep.Admission == nil || ep.Stream.Count != 1 || ep.FirstBody != nil {
				t.Fatalf("WebSocket timing: %+v", ep)
			}
			switch mode {
			case "lost", "lost-client-fin":
				if rt.sched.statusFor(entry) != StatusFailed || ended.RequestsFailed != failed+1 || l.startCount() != 1 {
					t.Fatalf("lost session: model = %s, new failures = %d, starts = %d", rt.sched.statusFor(entry), ended.RequestsFailed-failed, l.startCount())
				}
			case "close", "half-close":
				if rt.sched.statusFor(entry) != StatusReady || ended.RequestsFailed != failed {
					t.Fatal("clean WebSocket close treated as engine failure")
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
