package router

import (
	"context"
	"crypto/sha1" // RFC 6455 handshake
	"encoding/base64"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// Only the authenticated worker route emits this signal. Rebuild the public
// error on the master without reading a potentially unbounded handshake body.
const queueTimeoutHeader = "X-Llmmgr-Queue-Timeout"

func websocketToken(h http.Header, field, token string) bool {
	for _, line := range h.Values(field) {
		for part := range strings.SplitSeq(line, ",") {
			if strings.EqualFold(strings.TrimSpace(part), token) {
				return true
			}
		}
	}
	return false
}

// Only server-to-server clients. Browser origins and credential-bearing
// subprotocols are not supported. Do not negotiate compression extensions.
func realtimeModel(r *http.Request) (string, bool) {
	query, err := url.ParseQuery(r.URL.RawQuery)
	h := r.Header
	if err != nil || len(query) != 1 || len(query["model"]) != 1 || query.Get("model") == "" ||
		r.ProtoMajor != 1 || r.ProtoMinor != 1 || r.ContentLength != 0 ||
		len(h.Values("Origin")) != 0 || len(h.Values("Sec-WebSocket-Protocol")) != 0 ||
		!websocketToken(h, "Connection", "upgrade") || len(h.Values("Upgrade")) != 1 || !strings.EqualFold(h.Get("Upgrade"), "websocket") ||
		len(h.Values("Sec-WebSocket-Version")) != 1 || h.Get("Sec-WebSocket-Version") != "13" || len(h.Values("Sec-WebSocket-Key")) != 1 {
		return "", false
	}
	key, err := base64.StdEncoding.Strict().DecodeString(h.Get("Sec-WebSocket-Key"))
	return query.Get("model"), err == nil && len(key) == 16
}

func (rt *Router) handleRealtime(route inferenceRoute, w *statusRecorder, r *http.Request, forwarded bool) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		route.writeError(w, 405, errTypeInvalidRequest, "method_not_allowed", "", "WebSocket upgrades require GET.")
		return
	}
	id, ok := realtimeModel(r)
	if !ok {
		route.writeError(w, 400, errTypeInvalidRequest, "invalid_upgrade", "", "Expected a WebSocket upgrade with one model query parameter.")
		return
	}
	rt.metrics.requestsTotal.Add(1)
	w.admitted = true
	entry, remote, finish, ok := rt.resolve(route, w, r, id, nil, affinityHint{})
	if !ok {
		return
	}
	if finish != nil {
		defer finish(affinityNeutral)
	}
	var target proxyTarget
	backendID := id
	if remote != nil {
		target = remote.target(id)
		backendID = remote.localID(id)
	} else {
		if !entry.Provisioned {
			route.writeUnprovisioned(w, entry)
			return
		}
		if !route.supported(entry) {
			route.writeError(w, 400, errTypeInvalidRequest, "unsupported_endpoint", "model", "The selected model does not support Realtime.")
			return
		}
		// The scheduler owns shutdown for queued waiters. A canceled client
		// context would otherwise hide the router_closing response.
		started := time.Now()
		lease, err := rt.sched.acquire(r.Context(), entry, admissionOptions{forwarded: forwarded, origin: r.Header.Get(originHeader)})
		if err != nil {
			if forwarded && errors.Is(err, ErrQueueTimeout) {
				w.Header().Set(queueTimeoutHeader, "1")
			}
			route.writeAcquireError(w, entry, err)
			return
		}
		w.metrics.admission.observe(time.Since(started))
		defer lease.Release()
		if lease.workload.PublicModelID != id {
			route.writeError(w, 409, errTypeInvalidRequest, "model_alias_conflict", "model", "Resident engine uses another public alias.")
			return
		}
		target.address = lease.Endpoint()
		target.resident = lease
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	stop := context.AfterFunc(rt.shutdown, cancel)
	defer stop()
	failed := func() {
		if rt.shutdown.Err() != nil {
			route.writeAcquireError(w, entry, ErrRouterClosed)
			return
		}
		route.writeError(w, 502, errTypeServer, "upstream_error", "", "Engine WebSocket upgrade failed.")
	}
	req, err := http.NewRequestWithContext(ctx, "GET", target.address+route.path+"?"+url.Values{"model": {backendID}}.Encode(), nil)
	if err != nil {
		failed()
		return
	}
	key := r.Header.Get("Sec-WebSocket-Key")
	req.Header = http.Header{"Connection": {"Upgrade"}, "Upgrade": {"websocket"}, "Sec-Websocket-Version": {"13"}, "Sec-Websocket-Key": {key}}
	target.authorize(req.Header, rt.cluster)
	transport := rt.transport.Clone()
	transport.ResponseHeaderTimeout = 10 * time.Second
	if remote != nil {
		transport.ResponseHeaderTimeout += rt.sched.cfg.LoadTimeout
	}
	transport.MaxResponseHeaderBytes = 32 << 10
	defer transport.CloseIdleConnections()
	resp, err := transport.RoundTrip(req)
	if err != nil {
		target.checkDisconnect(ctx, req.URL.Host, err)
		if remote != nil && ctx.Err() == nil {
			rt.cluster.drop(remote)
		}
		failed()
		return
	}
	closeBackend := sync.OnceFunc(func() { _ = resp.Body.Close() })
	defer closeBackend()
	// Preserve actionable worker admission errors without exposing a raw
	// upstream body, session credentials or untrusted response headers.
	if remote != nil && resp.StatusCode != http.StatusSwitchingProtocols {
		switch resp.StatusCode {
		case http.StatusBadRequest:
			route.writeError(w, 400, errTypeInvalidRequest, "unsupported_endpoint", "model", "Worker does not support Realtime.")
		case http.StatusConflict, http.StatusNotFound:
			route.writeError(w, resp.StatusCode, errTypeInvalidRequest, "model_changed", "model", "Worker model changed. Refresh the model list.")
		case http.StatusTooManyRequests:
			route.writeAcquireError(w, entry, ErrQueueFull)
		case http.StatusServiceUnavailable:
			route.writeError(w, 503, errTypeServer, "model_unavailable", "model", "The worker could not serve this model.")
		case http.StatusGatewayTimeout:
			timeout := ErrLoadTimeout
			if resp.Header.Get(queueTimeoutHeader) == "1" {
				timeout = ErrQueueTimeout
			}
			route.writeAcquireError(w, CatalogEntry{PublicID: id}, timeout)
		default:
			failed()
		}
		return
	}
	backend, ok := resp.Body.(io.ReadWriteCloser)
	digest := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	accept := base64.StdEncoding.EncodeToString(digest[:])
	if !ok || ctx.Err() != nil || rt.shutdown.Err() != nil || resp.StatusCode != 101 ||
		!websocketToken(resp.Header, "Connection", "upgrade") || len(resp.Header.Values("Upgrade")) != 1 || !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") ||
		len(resp.Header.Values("Sec-WebSocket-Accept")) != 1 || resp.Header.Get("Sec-WebSocket-Accept") != accept ||
		len(resp.Header.Values("Sec-WebSocket-Protocol")) != 0 || len(resp.Header.Values("Sec-WebSocket-Extensions")) != 0 {
		failed()
		return
	}
	client, buffer, err := http.NewResponseController(w).Hijack()
	if err != nil {
		failed()
		return
	}
	// Preserve already-buffered client frames. A blocked writer is interrupted
	// on either peer's EOF, cancellation, or router shutdown, even after hijack.
	closeBoth := sync.OnceFunc(func() { _ = client.Close(); closeBackend() })
	defer closeBoth()
	interrupt := context.AfterFunc(ctx, closeBoth)
	defer interrupt()
	if ctx.Err() != nil || rt.shutdown.Err() != nil {
		return
	}
	_ = client.SetDeadline(time.Now().Add(10 * time.Second))
	if _, err := buffer.WriteString("HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n"); err != nil || buffer.Flush() != nil {
		return
	}
	_ = client.SetDeadline(time.Time{})
	w.status = 101
	w.beginStream()
	// A peer can half-close after its Close frame. Give the other direction
	// a bounded opportunity to return the final frame before closing both.
	var halfClose sync.Once
	var deadline *time.Timer
	relay := func(dst io.Writer, src *realtimeReader) error {
		// Keep both directions streaming through a bounded, reusable buffer.
		// Hide ReaderFrom so the TCP socket doesn't allocate its own buffer.
		buf := sharedProxyBufPool.Get()
		_, err := io.CopyBuffer(struct{ io.Writer }{dst}, src, buf)
		sharedProxyBufPool.Put(buf)
		if err == nil {
			if half, ok := dst.(interface{ CloseWrite() error }); ok && half.CloseWrite() == nil {
				halfClose.Do(func() { deadline = time.AfterFunc(time.Second, closeBoth) })
				return nil
			}
		}
		closeBoth()
		return err
	}
	done := make(chan error, 1)
	// Drain only the bytes buffered by net/http, then read the hijacked
	// connection directly. Its HTTP reader cancels the request on read EOF,
	// which would discard the engine's reply to a TCP half-close.
	incoming := realtimeReader{Reader: io.MultiReader(io.LimitReader(buffer.Reader, int64(buffer.Reader.Buffered())), client), masked: true}
	outgoing := realtimeReader{Reader: backend}
	go func() { done <- relay(backend, &incoming) }()
	readErr := relay(client, &outgoing)
	writeErr := <-done
	if deadline != nil {
		deadline.Stop()
	}
	// A bare FIN is ambiguous: the engine can have lost its listener just
	// as the client disconnected. An orderly WebSocket close needs no dial.
	if outgoing.closed || (incoming.closed && writeErr == nil) {
		return
	}
	// A client FIN can close both relays before the backend EOF is read.
	// Either copy may report nil, so normalize EOF after selecting the error.
	if errors.Is(readErr, net.ErrClosed) {
		readErr = writeErr
	}
	if readErr == nil {
		readErr = io.EOF
	}
	w.lostEngine = target.checkDisconnect(ctx, req.URL.Host, readErr)
}

// realtimeReader watches only the frame boundaries needed to recognize a
// complete RFC 6455 Close frame. Never scan, unmask or buffer the payload.
// If framing is invalid, keep relaying bytes and fall back to the TCP check.
type realtimeReader struct {
	io.Reader
	masked    bool
	header    [10]byte
	have      int
	remaining uint64
	closed    bool
	invalid   bool
}

func (r *realtimeReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	r.observe(p[:n])
	return n, err
}

func (r *realtimeReader) observe(p []byte) {
	for len(p) != 0 && !r.closed && !r.invalid {
		if r.remaining == 0 {
			if r.have < 2 {
				n := copy(r.header[r.have:2], p)
				r.have += n
				p = p[n:]
				if r.have < 2 {
					return
				}
			}
			first, size := r.header[0], r.header[1]&127
			op := first & 0x0f
			if (r.header[1]&128 != 0) != r.masked || first&0x70 != 0 ||
				(op > 2 && op < 8) || op > 10 ||
				(op >= 8 && (first&128 == 0 || size > 125)) || (op == 8 && size == 1) {
				r.invalid = true
				return
			}
			if size < 126 {
				r.remaining = uint64(size)
			} else {
				need := 4
				if size == 127 {
					need = 10
				}
				n := copy(r.header[r.have:need], p)
				r.have += n
				if r.have < need {
					return
				}
				p = p[n:]
				if size == 126 {
					r.remaining = uint64(binary.BigEndian.Uint16(r.header[2:4]))
					r.invalid = r.remaining < 126
				} else {
					r.remaining = binary.BigEndian.Uint64(r.header[2:])
					r.invalid = r.remaining < 1<<16 || r.remaining >= 1<<63
				}
				if r.invalid {
					return
				}
			}
			if r.masked {
				r.remaining += 4 // masking key
			}
			r.have = 0
		}
		skip := min(r.remaining, uint64(len(p)))
		r.remaining -= skip
		p = p[skip:]
		r.closed = r.remaining == 0 && r.header[0] == 0x88
	}
}
